import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { MessageCircle } from "lucide-react";
import ChatWindow from "@/features/assistant/components/ChatWindow";

/**
 * The fare assistant: a floating button at the bottom right (above the mobile bottom navigation)
 * that opens a chat window in place. The window keeps its conversation while it is open; closing it
 * ends the on-screen thread, and the agent still remembers the session for follow-ups.
 */
const AssistantLauncher = () => {
  const [open, setOpen] = useState(false);
  const still = useReducedMotion();
  return (
    <>
      <AnimatePresence>
        {!open && (
          <motion.button
            key="launcher"
            type="button"
            onClick={() => setOpen(true)}
            initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={still ? { opacity: 0 } : { opacity: 0, scale: 0.8 }}
            whileHover={still ? undefined : { scale: 1.04 }}
            whileTap={still ? undefined : { scale: 0.96 }}
            className="fixed bottom-[calc(96px+env(safe-area-inset-bottom))] right-4 z-40 flex h-14 items-center gap-2 rounded-full bg-forest-900 pl-4 pr-5 text-sm font-semibold text-cloud-0 shadow-xl focus:outline-none focus-visible:ring-2 focus-visible:ring-lime-500 lg:bottom-6 lg:right-6"
          >
            <span className="relative flex h-8 w-8 items-center justify-center rounded-full bg-lime-500 text-forest-900">
              <MessageCircle className="h-4 w-4" aria-hidden="true" />
              {!still && (
                <motion.span
                  className="absolute inset-0 rounded-full bg-lime-500"
                  animate={{ scale: [1, 1.6], opacity: [0.5, 0] }}
                  transition={{ duration: 1.8, repeat: Infinity, repeatDelay: 2.2 }}
                  aria-hidden="true"
                />
              )}
            </span>
            Ask the assistant
          </motion.button>
        )}
      </AnimatePresence>
      <AnimatePresence>{open && <ChatWindow key="window" onClose={() => setOpen(false)} />}</AnimatePresence>
    </>
  );
};

export default AssistantLauncher;
