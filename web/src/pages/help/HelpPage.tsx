import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { BookOpen, Send, Sparkles } from "lucide-react";
import { useAskHelp, useHelpTopics, type HelpAnswer } from "../../api/help";
import { Markdown } from "../../lib/markdown";
import { Notice, Spinner } from "../seller/parts";

const EXAMPLES = [
  "Berapa batas waktu retur?",
  "Apakah bisa bayar pakai COD?",
  "Berapa lama pengiriman ke Surabaya?",
  "How should I store my perfume?",
  "Apakah Kala Studio menjual laptop?",
];
const MAX_CHARS = 500;

type Turn = { id: number; question: string; answer?: HelpAnswer; error?: string };

/** Buyer help assistant: answers from the public help documents, shows its sources and its searches. */
export default function HelpPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const ask = useAskHelp();
  const topics = useHelpTopics();
  const endRef = useRef<HTMLDivElement>(null);
  const nextId = useRef(1);
  const busy = ask.isPending;

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length]);

  const send = (text: string) => {
    const question = text.trim();
    if (!question || busy) return;
    const id = nextId.current++;
    setDraft("");
    setTurns((all) => [...all, { id, question }]);
    ask.mutate(question, {
      onSuccess: (answer) => setTurns((all) => all.map((t) => (t.id === id ? { ...t, answer } : t))),
      onError: (error) =>
        setTurns((all) => all.map((t) => (t.id === id ? { ...t, error: error.message } : t))),
    });
  };

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    send(draft);
  };

  const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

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

      <section aria-label="Contoh pertanyaan" className="flex flex-wrap gap-2">
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            className="pill bg-surface text-ink ring-1 ring-line hover:ring-ink disabled:opacity-50"
            onClick={() => send(example)}
            disabled={busy}
          >
            {example}
          </button>
        ))}
      </section>

      <section
        aria-live="polite"
        aria-label="Percakapan"
        className="flex min-h-[320px] flex-col gap-4 rounded-2xl border border-line bg-surface p-4"
      >
        {turns.length === 0 && (
          <p className="m-auto max-w-sm text-center text-sm text-muted">
            Tanyakan soal pengiriman, retur, ukuran, pembayaran, garansi, atau perawatan produk. Bisa dalam Bahasa
            Indonesia atau Inggris.
          </p>
        )}
        {turns.map((turn) => (
          <div key={turn.id} className="flex flex-col gap-3">
            <div className="self-end rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-[15px] text-paper">
              {turn.question}
            </div>
            <AgentTurn turn={turn} />
          </div>
        ))}
        <div ref={endRef} />
      </section>

      <form onSubmit={submit} className="flex items-end gap-2">
        <label className="flex-1">
          <span className="sr-only">Pertanyaanmu</span>
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value.slice(0, MAX_CHARS))}
            onKeyDown={onKey}
            rows={2}
            placeholder="Tulis pertanyaanmu… (Enter untuk kirim)"
            className="field resize-none"
            disabled={busy}
          />
          <span className="mt-1 block text-right text-xs text-muted tabular-nums">
            {draft.length}/{MAX_CHARS}
          </span>
        </label>
        <button className="btn-accent !px-4" type="submit" disabled={busy || !draft.trim()} aria-label="Kirim">
          <Send size={16} aria-hidden />
        </button>
      </form>
      {topics.isError && <Notice tone="warn">Daftar topik belum bisa dimuat, tapi kamu tetap bisa bertanya.</Notice>}
    </div>
  );
}

function AgentTurn({ turn }: { turn: Turn }) {
  if (turn.error) return <Notice tone="bad">{turn.error}</Notice>;
  if (!turn.answer) {
    return (
      <div className="self-start">
        <Spinner label="Mencari di dokumen…" />
      </div>
    );
  }
  const { answer } = turn;
  const answered = answer.outcome === "answer";
  return (
    <div className="flex max-w-[92%] flex-col gap-3 self-start">
      <div className="rounded-2xl rounded-bl-md bg-sand px-4 py-3 text-[15px] leading-relaxed text-ink">
        {answered && answer.text ? (
          <Markdown text={answer.text} />
        ) : (
          <div className="flex flex-col gap-1">
            <p className="font-medium">Belum ada jawaban di dokumen kami.</p>
            {answer.reason && <p className="text-sm text-muted">{answer.reason}</p>}
            <p className="text-sm text-muted">Coba tanyakan dengan kata lain, atau hubungi layanan pelanggan lewat halaman Bantuan.</p>
          </div>
        )}
      </div>

      {answer.sources.length > 0 && (
        <div className="flex flex-col gap-2">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">Sumber</p>
          {answer.sources.map((source) => (
            <details key={source.doc_id} className="group rounded-xl border border-line bg-paper px-3 py-2 text-sm">
              <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-ink">
                <span className="flex items-center gap-2">
                  <BookOpen size={14} aria-hidden className="text-accent" /> {source.title}
                </span>
                <span className="text-xs text-muted group-open:hidden">lihat kutipan</span>
              </summary>
              {source.excerpt && (
                <blockquote className="mt-2 border-l-2 border-accent pl-3 text-muted whitespace-pre-line">
                  {source.excerpt}
                </blockquote>
              )}
            </details>
          ))}
        </div>
      )}

      {answer.searches.length > 0 && (
        <details className="rounded-xl border border-dashed border-line px-3 py-2 text-xs text-muted">
          <summary className="cursor-pointer">
            <Sparkles size={12} className="inline" aria-hidden /> Proses agent: {answer.searches.length} pencarian
          </summary>
          <ol className="mt-2 flex flex-col gap-2">
            {answer.searches.map((search, i) => (
              <li key={i}>
                <span className="text-ink">Cari: “{search.query}”</span>
                <span className="block">
                  {search.hits.length === 0
                    ? "tidak ada dokumen yang cocok"
                    : search.hits.map((hit) => `${hit.doc_id} (${hit.section || "umum"})`).join(" · ")}
                </span>
              </li>
            ))}
          </ol>
        </details>
      )}

      {answer.mode === "fake" && (
        <p className="text-xs text-muted">Mode demo: tanpa model AI, jawaban adalah potongan dokumen yang paling cocok.</p>
      )}
    </div>
  );
}
