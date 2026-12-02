import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { BookOpen, Send, Sparkles } from "lucide-react";
import { useAskHelp, useHelpTopics, type HelpAnswer } from "../api/help";
import { Markdown } from "../lib/markdown";
import { Notice, Spinner } from "../pages/seller/parts";

export const EXAMPLES = [
  "Berapa batas waktu retur?",
  "Apakah bisa bayar pakai COD?",
  "Berapa lama pengiriman ke Surabaya?",
  "How should I store my perfume?",
  "Apakah Kala Studio menjual laptop?",
];
const MAX_CHARS = 500;

type Turn = { id: number; question: string; answer?: HelpAnswer; error?: string };

/** The buyer help conversation. Used on /bantuan (full page) and in the popup (compact). */
export function HelpChat({ compact = false }: { compact?: boolean }) {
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
      onError: (error) => setTurns((all) => all.map((t) => (t.id === id ? { ...t, error: error.message } : t))),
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
    <div className={`flex min-h-0 flex-1 flex-col gap-3 ${compact ? "" : "gap-6"}`}>
      {!compact && <HelpExamples onPick={send} disabled={busy} />}
      <section
        aria-live="polite"
        aria-label="Percakapan"
        className={`flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto ${
          compact ? "p-4" : "min-h-[320px] rounded-2xl border border-line bg-surface p-4"
        }`}
      >
        {turns.length === 0 && (
          <div className="m-auto flex max-w-xs flex-col items-center gap-3 text-center text-sm text-muted">
            <p>
              Tanyakan soal pengiriman, retur, ukuran, pembayaran, garansi, atau perawatan produk. Bisa dalam Bahasa
              Indonesia atau Inggris.
            </p>
            {compact && (
              <div className="flex flex-wrap justify-center gap-1.5">
                {EXAMPLES.slice(0, 3).map((example) => (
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
              </div>
            )}
          </div>
        )}
        {turns.map((turn) => (
          <div key={turn.id} className="flex flex-col gap-3">
            <div className="self-end rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-[15px] text-paper">{turn.question}</div>
            <AgentTurn turn={turn} />
          </div>
        ))}
        <div ref={endRef} />
      </section>

      <form onSubmit={submit} className={`flex items-end gap-2 ${compact ? "px-3 pb-3" : ""}`}>
        <label className="flex-1">
          <span className="sr-only">Pertanyaanmu</span>
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value.slice(0, MAX_CHARS))}
            onKeyDown={onKey}
            rows={compact ? 1 : 2}
            placeholder="Tulis pertanyaanmu… (Enter untuk kirim)"
            className="field resize-none"
            disabled={busy}
          />
          {!compact && (
            <span className="mt-1 block text-right text-xs text-muted tabular-nums">
              {draft.length}/{MAX_CHARS}
            </span>
          )}
        </label>
        <button className="btn-accent !px-4" type="submit" disabled={busy || !draft.trim()} aria-label="Kirim">
          <Send size={16} aria-hidden />
        </button>
      </form>
      {!compact && topics.isError && (
        <Notice tone="warn">Daftar topik belum bisa dimuat, tapi kamu tetap bisa bertanya.</Notice>
      )}
    </div>
  );
}

function HelpExamples({ onPick, disabled }: { onPick: (q: string) => void; disabled: boolean }) {
  return (
    <section aria-label="Contoh pertanyaan" className="flex flex-wrap gap-2">
      {EXAMPLES.map((example) => (
        <button
          key={example}
          type="button"
          className="pill bg-surface text-ink ring-1 ring-line hover:ring-ink disabled:opacity-50"
          onClick={() => onPick(example)}
          disabled={disabled}
        >
          {example}
        </button>
      ))}
    </section>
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
            {answer.outcome === "none" ? (
              <>
                <p className="font-medium">Asisten belum bisa menjawab pertanyaan ini.</p>
                <p className="text-sm text-muted">Coba tulis ulang dengan kata yang lebih spesifik.</p>
              </>
            ) : (
              <>
                <p className="font-medium">Belum ada jawaban di dokumen kami.</p>
                {answer.reason && <p className="text-sm text-muted">{answer.reason}</p>}
                <p className="text-sm text-muted">Coba tanyakan dengan kata lain, atau hubungi layanan pelanggan lewat halaman Bantuan.</p>
              </>
            )}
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
