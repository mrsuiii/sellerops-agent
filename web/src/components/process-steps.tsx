import { Bot, CheckCircle2, History } from "lucide-react";

const STEPS = [
  { icon: Bot, title: "Agent mengusulkan", text: "Dari data penjualan dan produk, agent menulis perubahan caption." },
  { icon: CheckCircle2, title: "Kamu memutuskan", text: "Lihat perbedaannya, lalu setujui, tolak dengan catatan, atau batalkan." },
  { icon: History, title: "Toko berubah, tercatat", text: "Caption tampil di toko hanya setelah disetujui, dan bisa dikembalikan." },
] as const;

/** The seller's workflow in three steps, so the page explains itself before anything happens. */
export function ProcessSteps() {
  return (
    <ol className="grid gap-3 sm:grid-cols-3" aria-label="Cara kerja">
      {STEPS.map((step, i) => (
        <li key={step.title} className="panel flex gap-3 p-4">
          <span className="grid size-9 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
            <step.icon size={18} aria-hidden />
          </span>
          <span className="flex flex-col gap-0.5">
            <span className="text-sm font-medium text-ink">
              {i + 1}. {step.title}
            </span>
            <span className="text-xs leading-relaxed text-muted">{step.text}</span>
          </span>
        </li>
      ))}
    </ol>
  );
}
