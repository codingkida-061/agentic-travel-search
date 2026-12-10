import { ASSISTANT_API_URL } from "@/shared/api/config";
import { refreshSessionOnce } from "@/shared/api/client";
import { getAccessToken } from "@/shared/api/tokenStore";
import type { ChatEvent } from "@/features/assistant/types";

/**
 * The fare assistant (gt-agentic-travel-search), served behind the portal's reverse proxy at
 * /assistant-api. A separate service from the portal backend, signed in the same way: the agent's
 * portal access token as a bearer header, refreshed once on a 401 through the portal's own flow.
 *
 * `fetch` rather than the shared axios client because the reply is a stream: one JSON event per
 * line, shown as it arrives (status, cards, then the checked reply).
 */

/** What the chat says when something fails: a plain sentence, never a status code. */
export class AssistantError extends Error {}

const UNREACHABLE = "The assistant is not reachable right now. Please try again.";
const SESSION_KEY = "gt-assistant-session";

const freshId = (): string =>
  globalThis.crypto?.randomUUID?.() ??
  `s-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

/** One conversation per browser tab, so follow-ups read with what came before. */
export const assistantSessionId = (): string => {
  try {
    const known = sessionStorage.getItem(SESSION_KEY);
    if (known) return known;
    const fresh = freshId();
    sessionStorage.setItem(SESSION_KEY, fresh);
    return fresh;
  } catch {
    return freshId(); // storage blocked: this chat simply has no memory after a reload
  }
};

const post = (query: string, sessionId: string, signal: AbortSignal): Promise<Response> => {
  const token = getAccessToken();
  return fetch(`${ASSISTANT_API_URL}/chat`, {
    method: "POST",
    credentials: "include",
    signal,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ query, session_id: sessionId }),
  });
};

const detailOf = async (response: Response): Promise<string> => {
  try {
    const body = (await response.json()) as { detail?: unknown };
    return typeof body.detail === "string" ? body.detail : UNREACHABLE;
  } catch {
    return UNREACHABLE;
  }
};

/** Ask the agent; `onEvent` is called for each event as it arrives. Rejects with `AssistantError`. */
export const streamChat = async (
  query: string,
  sessionId: string,
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> => {
  let response: Response;
  try {
    response = await post(query, sessionId, signal);
    if (response.status === 401) {
      await refreshSessionOnce();
      response = await post(query, sessionId, signal);
    }
  } catch (error) {
    if (signal.aborted) throw error;
    throw new AssistantError(UNREACHABLE);
  }
  if (!response.ok || !response.body) throw new AssistantError(await detailOf(response));

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const emit = (line: string) => {
    if (!line.trim()) return;
    try {
      onEvent(JSON.parse(line) as ChatEvent);
    } catch {
      // a broken line is skipped; the stream's own `error` event covers real failures
    }
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    lines.forEach(emit);
  }
  emit(buffer);
};
