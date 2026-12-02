import { BookOpen } from "lucide-react";
import { HelpChat } from "../../components/help-chat";

/** Buyer help assistant, full page. The same conversation is available as a popup from the robot button. */
export default function HelpPage() {
  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-6">
      <header className="flex flex-col gap-2">
        <p className="inline-flex w-fit items-center gap-2 rounded-full bg-accent-soft px-3 py-1 text-xs text-accent-strong">
          <BookOpen size={14} aria-hidden /> Bantuan pembeli
        </p>
        <h1 className="font-display text-3xl tracking-tight">Tanya asisten Kala Studio</h1>
        <p className="text-sm text-muted">
          Jawaban diambil dari dokumen bantuan kami, lengkap dengan sumbernya. Kalau jawabannya tidak ada di
          dokumen, asisten akan bilang belum tahu dan tidak menebak.
        </p>
      </header>
      <HelpChat />
    </div>
  );
}
