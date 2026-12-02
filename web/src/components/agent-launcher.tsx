import { Bot } from "lucide-react";
import { Link } from "react-router";

// The agent, always one click away: a robot button in the bottom-right corner.
// Pass ``onClick`` to open a panel in place, or ``to`` to go to a page.
type Props = { label: string; hint: string } & ({ onClick: () => void; to?: never } | { to: string; onClick?: never });

export function AgentLauncher({ label, hint, onClick, to }: Props) {
  const body = (
    <>
      <span className="hidden max-w-[16rem] rounded-2xl rounded-br-md bg-ink px-3 py-2 text-left text-xs leading-snug text-paper shadow-lg sm:block">
        <span className="block font-medium">{label}</span>
        <span className="block text-paper/75">{hint}</span>
      </span>
      <span className="relative grid size-14 shrink-0 place-items-center rounded-full bg-accent text-paper shadow-xl ring-4 ring-paper transition group-hover:scale-105">
        <Bot size={26} aria-hidden />
        <span className="absolute right-0.5 top-0.5 size-3 rounded-full bg-sage ring-2 ring-accent" aria-hidden />
      </span>
    </>
  );
  const className = "group fixed bottom-5 right-4 z-40 flex items-center gap-3 sm:bottom-6 sm:right-6";
  return to ? (
    <Link to={to} className={className} aria-label={`${label}. ${hint}`}>
      {body}
    </Link>
  ) : (
    <button type="button" onClick={onClick} className={className} aria-label={`${label}. ${hint}`}>
      {body}
    </button>
  );
}
