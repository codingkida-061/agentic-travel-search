import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { ArrowUp, Sparkles, X } from "lucide-react";
import { AssistantError, assistantSessionId, streamChat } from "@/features/assistant/api/assistantClient";
import CardView from "@/features/assistant/components/Cards";
import type { ChatEvent, ChatMessage } from "@/features/assistant/types";

const WELCOME = "Hi! Ask me for fares, a supplier comparison, the cheapest day of a week, or a fare rule.";
const STARTERS = ["Cheapest Delhi to Dubai next Friday", "Compare suppliers DEL to BOM tomorrow", "Cheapest day next week DEL to DXB"];
const UNREACHABLE = "The assistant is not reachable right now. Please try again.";

type AssistantMessage = Extract<ChatMessage, { role: "assistant" }>;

const TypingDots = () => (
  <span className="inline-flex items-center gap-1" aria-hidden="true">
    {[0, 1, 2].map((dot) => (
      <motion.span
        key={dot}
        className="h-1.5 w-1.5 rounded-full bg-forest-700"
        animate={{ opacity: [0.3, 1, 0.3], y: [0, -2, 0] }}
        transition={{ duration: 0.9, repeat: Infinity, delay: dot * 0.15 }}
      />
    ))}
  </span>
);

interface ChatWindowProps {
  onClose: () => void;
}

const ChatWindow = ({ onClose }: ChatWindowProps) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [suggestions, setSuggestions] = useState<string[]>(STARTERS);
  const [offline, setOffline] = useState(false);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const sessionId = useRef(assistantSessionId());
  const nextId = useRef(1);
  const abort = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const navigate = useNavigate();
  const still = useReducedMotion();

  useEffect(() => {
    inputRef.current?.focus();
    return () => abort.current?.abort();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "end" });
  }, [messages, still]);

  const patch = useCallback((id: number, change: (message: AssistantMessage) => AssistantMessage) => {
    setMessages((all) => all.map((m) => (m.id === id && m.role === "assistant" ? change(m) : m)));
  }, []);

  const ask = useCallback(
    async (text: string) => {
      const query = text.trim();
      if (!query || busy) return;
      const replyId = nextId.current + 1;
      nextId.current += 2;
      setDraft("");
      setBusy(true);
      setSuggestions([]);
      // the reply bubble appears at once with a typing indicator: feedback well inside 400 ms
      setMessages((all) => [
        ...all,
        { id: replyId - 1, role: "user", text: query },
        { id: replyId, role: "assistant", status: "Thinking…", cards: [], text: null, error: null },
      ]);
      const controller = new AbortController();
      abort.current = controller;
      const onEvent = (event: ChatEvent) => {
        if (event.type === "status") patch(replyId, (m) => ({ ...m, status: event.text }));
        else if (event.type === "card") patch(replyId, (m) => ({ ...m, cards: [...m.cards, event.card] }));
        else if (event.type === "text") patch(replyId, (m) => ({ ...m, text: event.text, status: null }));
        else if (event.type === "error") patch(replyId, (m) => ({ ...m, error: event.text, status: null }));
        else {
          setSuggestions(event.suggestions);
          setOffline(event.mode === "offline");
        }
      };
      try {
        await streamChat(query, sessionId.current, onEvent, controller.signal);
        patch(replyId, (m) => (m.text === null && m.error === null ? { ...m, error: UNREACHABLE, status: null } : { ...m, status: null }));
      } catch (error) {
        if (!controller.signal.aborted) {
          const message = error instanceof AssistantError ? error.message : UNREACHABLE;
          patch(replyId, (m) => ({ ...m, error: message, status: null }));
        }
      } finally {
        setBusy(false);
        inputRef.current?.focus();
      }
    },
    [busy, patch],
  );

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    void ask(draft);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void ask(draft);
    }
    if (event.key === "Escape") onClose();
  };

  const onOpen = (link: string) => {
    onClose();
    navigate(link);
  };

  const enter = still ? {} : { initial: { opacity: 0, y: 8 }, animate: { opacity: 1, y: 0 }, transition: { duration: 0.22 } };

  return (
    <motion.div
      role="dialog"
      aria-label="Fare assistant"
      initial={still ? { opacity: 0 } : { opacity: 0, y: 24, scale: 0.96 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={still ? { opacity: 0 } : { opacity: 0, y: 24, scale: 0.96 }}
      transition={{ type: "spring", stiffness: 380, damping: 32 }}
      style={{ transformOrigin: "bottom right" }}
      className="fixed inset-0 z-50 flex flex-col overflow-hidden bg-cloud-50 shadow-2xl sm:inset-auto sm:bottom-6 sm:right-6 sm:h-[min(680px,calc(100dvh-48px))] sm:w-[408px] sm:rounded-3xl sm:border sm:border-cloud-200"
    >
      <header className="flex items-center gap-3 bg-forest-900 px-4 py-3 text-cloud-0">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-lime-500 text-forest-900">
          <Sparkles className="h-4 w-4" aria-hidden="true" />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold leading-tight">Fare assistant</p>
          <p className="flex items-center gap-1.5 text-[11px] text-cloud-0/70">
            <span className={`h-1.5 w-1.5 rounded-full ${offline ? "bg-amber-600" : "bg-lime-500"}`} aria-hidden="true" />
            {offline ? "Basic mode: chat model offline" : "Your agency's prices · never books"}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close the assistant"
          className="flex h-11 w-11 items-center justify-center rounded-full text-cloud-0/80 hover:bg-forest-800 hover:text-cloud-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-lime-500"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </header>

      <div className="flex-1 space-y-3 overflow-y-auto px-3.5 py-4" aria-live="polite">
        <div className="max-w-[88%] rounded-2xl rounded-tl-md bg-cloud-0 px-3.5 py-2.5 text-[13.5px] leading-relaxed text-forest-900 shadow-sm">
          {WELCOME}
        </div>
        {messages.map((message) =>
          message.role === "user" ? (
            <motion.div key={message.id} {...enter} className="flex justify-end">
              <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-forest-900 px-3.5 py-2.5 text-[13.5px] leading-relaxed text-cloud-0">
                {message.text}
              </p>
            </motion.div>
          ) : (
            <motion.div key={message.id} {...enter} className="space-y-2">
              {message.cards.map((card, index) => (
                <motion.div key={index} {...enter}>
                  <CardView card={card} onAsk={(q) => void ask(q)} onOpen={onOpen} />
                </motion.div>
              ))}
              {message.status && (
                <p className="inline-flex items-center gap-2 rounded-2xl rounded-tl-md bg-cloud-0 px-3.5 py-2.5 text-[12.5px] text-ink-600 shadow-sm">
                  <TypingDots /> {message.status}
                </p>
              )}
              {message.text && (
                <p className="max-w-[92%] whitespace-pre-wrap break-words rounded-2xl rounded-tl-md bg-cloud-0 px-3.5 py-2.5 text-[13.5px] leading-relaxed text-forest-900 shadow-sm">
                  {message.text}
                </p>
              )}
              {message.error && (
                <p role="alert" className="max-w-[92%] rounded-2xl rounded-tl-md border border-red-500/40 bg-cloud-0 px-3.5 py-2.5 text-[13px] text-forest-900">
                  {message.error}
                </p>
              )}
            </motion.div>
          ),
        )}
        <div ref={endRef} />
      </div>

      <AnimatePresence initial={false}>
        {suggestions.length > 0 && !busy && (
          <motion.div
            initial={still ? false : { opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={still ? { opacity: 0 } : { opacity: 0, height: 0 }}
            className="hide-scrollbar flex gap-2 overflow-x-auto px-3.5 pb-2"
          >
            {suggestions.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                onClick={() => void ask(suggestion)}
                className="min-h-9 shrink-0 rounded-full border border-forest-700/25 bg-cloud-0 px-3 text-[12px] font-medium text-forest-900 transition-colors hover:border-forest-700 hover:bg-lime-100"
              >
                {suggestion}
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      <form onSubmit={onSubmit} className="flex items-end gap-2 border-t border-cloud-200 bg-cloud-0 px-3 py-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <label htmlFor="assistant-message" className="sr-only">
          Message the fare assistant
        </label>
        <textarea
          id="assistant-message"
          ref={inputRef}
          rows={1}
          value={draft}
          maxLength={2000}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask about a fare, e.g. Delhi to Dubai next Friday"
          className="max-h-28 min-h-11 flex-1 resize-none rounded-2xl border border-cloud-200 bg-cloud-50 px-3.5 py-2.5 text-[14px] leading-snug text-forest-900 placeholder:text-ink-400 focus:border-forest-700 focus:outline-none"
        />
        <motion.button
          type="submit"
          disabled={busy || !draft.trim()}
          whileTap={still ? undefined : { scale: 0.92 }}
          aria-label="Send"
          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-lime-500 text-forest-900 transition-opacity disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-forest-700"
        >
          <ArrowUp className="h-5 w-5" aria-hidden="true" />
        </motion.button>
      </form>
    </motion.div>
  );
};

export default ChatWindow;
