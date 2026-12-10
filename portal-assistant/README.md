# Portal assistant: the B2B Portal side

Everything the chat assistant needs inside the two portal repos, kept here so the portal repos stay
untouched until someone decides to apply it. The assistant service itself is the rest of this repo
(`prv.api.server`, `Dockerfile`).

```
B2B Portal UI (chat panel)  --/assistant-api/chat-->  assistant service (this repo, :8703)
                                                            |
                         portal backend  <--- sign-in check, cached search, live search, agency price
```

| Folder | Portal repo | Made on | What it adds |
|---|---|---|---|
| `frontend/` | `gt-b2b-portal-ui` | `85877c1` | The chat panel (`src/features/assistant/`), the launcher in `PortalLayout`, the `VITE_ASSISTANT_*` settings, the dev proxy in `vite.config.ts`, and the optional `/assistant-api/` proxy in the nginx image |
| `backend/` | `gt-portal-backend` | `120a503` | `POST /api/v1/assistant/cached-search` and `/assistant/price` (behind the portal's normal sign-in), and the cache-only mode of the search fan-out they use |

Each folder has:

- `files/`: new files, at their path in the portal repo;
- `assistant.patch`: the changes to existing portal files (only the changed lines, not whole files);
- `BASE_COMMIT`: the portal commit the patch was made on.

## Applying

On a clean checkout of the portal repo (a new branch is a good idea):

```bash
sh portal-assistant/apply.sh backend  /path/to/gt-portal-backend
sh portal-assistant/apply.sh frontend /path/to/gt-b2b-portal-ui
```

Nothing is committed for you; review with `git status` and `git diff`. On a newer portal commit the patch
is applied with a three-way merge, and any conflict is shown in the usual way. Apply the backend first: the
panel needs its endpoints.

Checked: applied to clean clones at the base commits, the result is identical to the working branches
(`feat/assistant-panel`, `feat/assistant-cache-only`).

## How agents get prices

Per question: the portal's search cache first; when it has nothing for the route and date, one live
search through the portal's own search. Prices are always the agency's (the portal's markup and supply
rules), and each card says where its price came from.

## Switching it on

| Where | Setting | Effect |
|---|---|---|
| UI build | `VITE_ASSISTANT_ENABLED=true` | Shows the "Ask the assistant" button. Unset: the panel is not in the page |
| UI build | `VITE_ASSISTANT_API_URL` (default `/assistant-api`) | Where the panel calls the assistant |
| UI container | `ASSISTANT_UPSTREAM=http://prv-assistant:8703` | nginx serves the assistant at `/assistant-api/` on the portal's origin. Unset: no proxy, the UI serves as before |
| Assistant | `PRV_PORTAL_URL`, `PRV_REDIS_URL`, `PRV_MAX_CHATS`, `PRV_LLM_*`, ... | See `DEPLOY.md` (next to this file) |

Full deployment guide, checks after deploying and the load test: `DEPLOY.md` (next to this file).

## Not included

- The backend's tests for the two endpoints (`tests/test_assistant_cache_only.py`,
  `tests/test_assistant_endpoints.py`, in the backend worktree; that `tests/` folder is git-ignored).
- The panel's local preview pages (`assistant-preview.html`, `src/__preview__/`).
