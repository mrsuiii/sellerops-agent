import { useEffect } from "react";
import { X } from "lucide-react";
import { HelpChat } from "./help-chat";

/** The buyer assistant as a small chat window in the bottom-right corner, opened by the robot button. */
export function HelpPopup({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEffect(() => {
    if (!open) return;
    const onEsc = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <section
      role="dialog"
      aria-label="Asisten Kala"
      className="fixed bottom-24 right-4 z-40 flex h-[min(600px,70dvh)] w-[min(380px,calc(100vw-2rem))] flex-col overflow-hidden rounded-3xl border border-line bg-paper shadow-2xl sm:right-6"
    >
      <header className="flex items-center justify-between gap-3 border-b border-line/70 bg-surface px-4 py-3">
        <div>
          <p className="font-display text-lg leading-tight">Asisten Kala</p>
          <p className="text-xs text-muted">Jawaban dari dokumen bantuan, dengan sumber</p>
        </div>
        <button type="button" onClick={onClose} className="btn-ghost !p-1.5" aria-label="Tutup asisten">
          <X size={16} aria-hidden />
        </button>
      </header>
      <HelpChat compact />
    </section>
  );
}
