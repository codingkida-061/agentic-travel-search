# Deploying the B2B Portal assistant

The assistant answers signed-in travel agents' fare, comparison and fare-calendar questions inside the B2B Portal. It never runs a live supplier search. Prices come, per travel date, from:

1. the portal's own search cache;
2. the recorded supplier responses;
3. an estimate.

The chat agent (`/api/chat`, the panel's conversation mode) is the exception: when the cache has nothing for a route and date, it may run one live search per question through the portal backend (25-40 s).

Every price is the agency's price, computed by the portal backend's own markup and supply rules.

## The pieces

```
B2B Portal UI (chat panel)  --/assistant-api/ask (agent's bearer token)-->  assistant container :8703
                                                                                  |
                         gt-portal-backend  <--- /api/v1/auth/me, /assistant/cached-search, /assistant/price
```

| Piece | Where the change is | What to deploy |
|---|---|---|
| Portal backend | `gt-portal-backend`, branch `feat/assistant-cache-only` (worktree `E:\ATS\gt-portal-backend-assistant`) | The cache-only fan-out, `plan_for_organization`, and `POST /api/v1/assistant/cached-search` and `/assistant/price`. Both routes sit behind the portal's normal sign-in and account checks. **Deploy this first.** |
| Assistant | this repo (`Dockerfile`) | The `prv.api.server` container, portal mode |
| Portal UI | `gt-b2b-portal-ui`, branch `feat/assistant-panel` (worktree `E:\ATS\gt-b2b-portal-ui-assistant`) | The chat panel. Hidden unless built with `VITE_ASSISTANT_ENABLED=true` |

The portal backend's `tests/` folder is git-ignored. Add the two new test files with `git add -f tests/test_assistant_cache_only.py tests/test_assistant_endpoints.py`.

## Assistant settings (environment)

| Variable | Default | Meaning |
|---|---|---|
| `PRV_MODE` | `portal` | `portal` for agents. `demo` serves recorded net fares without sign-in and refuses any host but 127.0.0.1 |
| `PRV_PORTAL_URL` | (required) | The portal backend as the container reaches it, e.g. `http://portal-backend:8000` |
| `PRV_DATA_DIR` | `/app/data` | Holds `interim/offers.db` (mount it read-only) |
| `PRV_HOST` / `PRV_PORT` | `0.0.0.0` / `8703` in the image | |
| `PRV_RATE_LIMIT` | `20` | Questions per agent per minute |
| `PRV_QUERY_LOG_DIR` | unset | Folder for the scrubbed query log (a writable volume) |
| `PRV_QUERY_LOG_SALT` | unset | Secret for hashing user, organization and session ids. **No salt, no log.** Keep it out of the image and the repo |
| `PRV_REDIS_URL` | unset | Redis for the per-agent limit and the conversations, e.g. `redis://redis:6379/3`. **Required to run more than one copy** (see below) |
| `PRV_MAX_CHATS` | `24` | Chats one copy answers at once (1-32). Past it agents get "busy, ask again in a minute" straight away |
| `PRV_LLM_URL` / `PRV_LLM_KEY` / `PRV_LLM_MODEL` | unset / unset / `Qwen/Qwen2.5-7B-Instruct-AWQ` | The chat model's OpenAI-compatible endpoint (vLLM on the GPU server). Unset or unreachable: shorthand fare requests still work through the rule-based reader |

Portal mode loads no language model and no embedding or NLI model. Fare-rule questions answer "not supported yet" until the model runs on a GPU.

## Run it locally (no Docker)

You need three terminals. Your usual portal backend on port 8000 runs from `E:\ATS\gt-portal-backend`, which does not have the assistant endpoints, so the worktree's copy runs on port 8010 beside it.

1. **Portal backend** (the worktree with the assistant endpoints). Copy your own `.env` into the worktree first; it is not in git:

   ```powershell
   Set-Location E:\ATS\gt-portal-backend-assistant
   Copy-Item ..\gt-portal-backend\.env .env
   uv sync --extra dev
   uv run uvicorn app.main:app --port 8010
   ```

   The portal cache is Redis. Without `REDIS_URL` in that `.env`, the cache is simply empty and the assistant answers from the recorded month and estimates.

2. **Assistant** (this repo, portal mode, no model loaded):

   ```powershell
   Set-Location E:\ATS\gt-agentic-travel-search
   uv run python -m prv.api.server --mode portal --portal-url http://127.0.0.1:8010
   ```

   Wait for `listening on http://127.0.0.1:8703`. The first start computes the estimator samples, about a minute; later starts reuse `data/interim/estimator_samples.json`.

3. **Portal UI** (the worktree with the panel). Copy your UI `.env`, point its API at port 8010 and turn the panel on:

   ```powershell
   Set-Location E:\ATS\gt-b2b-portal-ui-assistant
   Copy-Item ..\gt-b2b-portal-ui\.env .env
   # in .env: VITE_API_URL=http://localhost:8010  and add  VITE_ASSISTANT_ENABLED=true
   pnpm install
   pnpm dev
   ```

   Open http://localhost:8080/b2b-portal/, sign in as a test agent, and use the "Ask the assistant" button at the bottom right. In development, Vite forwards `/assistant-api` to port 8703.

   If sign-in fails with a CORS error, the backend's allowed origins in that `.env` need `http://localhost:8080`, as for your normal UI dev setup.

Stop the three terminals with Ctrl+C when you are done.

## Build and run (Docker)

```bash
docker build -t prv-assistant .
docker run -d --name prv-assistant -p 8703:8703 \
  -v /srv/prv/interim:/app/data/interim:ro \
  -v /srv/prv/querylog:/var/lib/prv/querylog \
  -e PRV_PORTAL_URL=http://portal-backend:8000 \
  -e PRV_QUERY_LOG_DIR=/var/lib/prv/querylog -e PRV_QUERY_LOG_SALT=... \
  prv-assistant
```

`/srv/prv/interim` needs `offers.db`. It may also hold `estimator_samples.json`, the estimator's cache. Without a usable cache the samples are recomputed at start (about a minute on 500k offers) and kept in memory. A read-only mount is fine. The image contains no company data.

## Reverse proxy

Serve the assistant on the portal's own origin, so the agent's token and cookie travel with each request.

**With the portal UI image** (branch `feat/assistant-panel`): its nginx does this itself when the container gets one variable:

```bash
docker run ... -e ASSISTANT_UPSTREAM=http://prv-assistant:8703 gt-b2b-portal-ui
```

Without the variable the UI serves exactly as before. The assistant's address is looked up per request, so the UI starts and keeps serving even when the assistant is down or not deployed (the chat gets a 502). In Kubernetes give the full service name (`http://prv-assistant.<namespace>.svc.cluster.local:8703`): nginx's resolver ignores DNS search domains. Script: `docker/40-assistant-proxy.sh` in the UI repo. Tested with nginx 1.27: no variable gives 404 at `/assistant-api/`; assistant down gives 502 with the portal still 200; assistant up streams each line as it is sent.

**In another reverse proxy**, the same block by hand:

```nginx
location /assistant-api/ {
    proxy_pass http://prv-assistant:8703/api/;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_set_header Authorization $http_authorization;
    proxy_buffering off;        # the chat reply streams line by line
    proxy_read_timeout 90s;     # a live supplier search takes 25-40 s
    client_max_body_size 16k;
}
```

Note: this proxy names the assistant directly, so nginx refuses to start while `prv-assistant` does not resolve.

## Portal UI build

```bash
VITE_ASSISTANT_ENABLED=true VITE_ASSISTANT_API_URL=/assistant-api pnpm run build
```

Building the UI before the assistant is deployed is safe as long as `VITE_ASSISTANT_ENABLED` is not set.

## Several copies and heavy use

The chat model runs on its own GPU server (vLLM), never on the portal's machines. If it is slow or down, portal search and booking are not affected, and the assistant falls back to the rule-based reader.

What holds the load:

- **Per agent**: `PRV_RATE_LIMIT` questions a minute (429 past it).
- **Per copy**: `PRV_MAX_CHATS` chats at once (503 "busy" past it, immediately, never a growing queue). Each streaming chat holds one of the server's ~40 worker threads, hence the cap of 32.
- **More copies**: set `PRV_REDIS_URL` and run 2 or more containers behind the same name. The limit and the conversations then live in Redis, so a follow-up can reach any copy. The portal's existing Redis works; use its own database number (e.g. `/3`). Keys are hashed ids with an expiry (conversations 2 h, limits 1 min). Without Redis, run **one** copy only, or agents lose their conversation between questions.
- **Redis down**: each copy limits on its own, conversations start fresh, and Redis is not tried again for 30 s. Only the first chat in that window waits for the connection timeout (about 4 s).

Before opening it to all agents, run a load test against staging with test agents' tokens:

```bash
uv run python scripts/load_test_chat.py --url https://staging.example/assistant-api \
    --tokens tokens.txt --users 400 --minutes 10 --think 300
```

That is 400 agents online, each asking about once in 5 minutes (about 80 questions a minute). It prints the ok / busy / rate-limited / error / timeout counts and p50/p95/p99 times to the first event and to the whole reply, split into LLM and rule-based answers. Cache misses become live supplier searches, so use staging only. Then roll out to a pilot group of agents first.

## What the estimator can do with today's data

Run on the 24 Oct build (1,149 samples, 150 routes, last search 24 Oct 2026):

- 6 routes have the 20 or more recorded searches an estimate needs. The backtest error could be measured on 3 of them: DEL-DXB 491 samples, 13.7 %; DEL-BOM 102 samples, 19.4 %; ATQ-DXB 47 samples, 25.7 %.
- Recorded searches start 21 days before departure, so estimates exist from about 14 days ahead.
- Example, 14 days after 24 Oct: DEL-DXB ₹14,696-16,838 (typical ₹14,900, 286 samples). These are net figures; agents see them with their markup.
- Every other route answers "no cached or recorded price" with a button to the portal's own search.

## Checks after deploying

1. `GET /assistant-api/health` → `{"status": "ok", "mode": "portal"}`.
2. Signed out: the panel answers "Sign in to the B2B Portal to use the assistant."
3. Search a route on the search page, then ask the assistant the same route and date. The answer says "Portal cache, n min old", with the same price as the search page for the same flight.
4. DEL-DXB on a recorded date: "Recorded on … (not live)", at the agency's price.
5. DEL-DXB 3 weeks out with nothing recorded: an estimate range with its error.
6. A route never searched: no price, and the "Search this in the portal" button opens the prefilled results page.
7. "Cheapest day this week DEL-DXB": a calendar with the source of each day.
8. A flight sold by two suppliers: supplier names only for a user with `supplier.view`, otherwise "Option A/B".
9. The 21st question in a minute: "Too many questions in a minute; wait a moment."
10. With the query log on: the day's file holds hashes and scrubbed text, and no names or phone numbers.
11. With two copies and `PRV_REDIS_URL` set: a follow-up question ("and the cheapest?") still knows the route, whichever copy answers it.

## Known limits

- **Old data.** The recorded month ends on 24 Oct 2026 and gets older every day. The portal cache is fresh but only covers routes agents searched recently.
- **Placeholder times.** OMS fixed-departure times in the logs look like placeholders (00:00-01:00). OMS is never served from recorded data, but check before relying on recorded times for other suppliers.
- **Scrubbing is a pattern list.** A passenger name typed with no title (MR/MS…) or label (`pax:`, `name:`) is not recognised.
