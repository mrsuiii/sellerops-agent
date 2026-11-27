import type { ReactNode } from "react";

// Minimal markdown for agent replies: **bold**, numbered and bulleted lists, paragraphs.
// Builds React nodes (no innerHTML), so model text cannot inject markup.

const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;
const BULLET = /^\s*[-*•]\s+(.*)$/;

function itemText(line: string, pattern: RegExp): string {
  return line.match(pattern)?.[1] ?? "";
}

/** Bold segments (**text**) inside one line. */
export function inlineMarkdown(line: string): ReactNode[] {
  return line.split(/\*\*(.+?)\*\*/g).map((part, i) => (i % 2 === 1 ? <strong key={i}>{part}</strong> : part));
}

export function Markdown({ text }: { text: string }) {
  const blocks = text.replace(/\r\n/g, "\n").trim().split(/\n{2,}/);
  return (
    <div className="flex flex-col gap-2">
      {blocks.map((block, i) => renderBlock(block, i))}
    </div>
  );
}

function renderBlock(block: string, key: number): ReactNode {
  const lines = block.split("\n").filter((line) => line.trim() !== "");
  if (lines.length > 0 && lines.every((line) => NUMBERED.test(line))) {
    return (
      <ol key={key} className="list-decimal space-y-1 pl-5">
        {lines.map((line, i) => (
          <li key={i}>{inlineMarkdown(itemText(line, NUMBERED))}</li>
        ))}
      </ol>
    );
  }
  if (lines.length > 0 && lines.every((line) => BULLET.test(line))) {
    return (
      <ul key={key} className="list-disc space-y-1 pl-5">
        {lines.map((line, i) => (
          <li key={i}>{inlineMarkdown(itemText(line, BULLET))}</li>
        ))}
      </ul>
    );
  }
  return (
    <p key={key}>
      {lines.map((line, i) => (
        <span key={i}>
          {i > 0 && <br />}
          {inlineMarkdown(line)}
        </span>
      ))}
    </p>
  );
}
