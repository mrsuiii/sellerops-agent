import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Markdown } from "./markdown";

describe("Markdown (agent replies)", () => {
  it("renders bold and a numbered list without literal asterisks", () => {
    const { container } = render(
      <Markdown text={"Lima produk:\n\n1. **Rolex Datejust** (FS097): stok 86\n2. **Party Glasses** (FS157): stok 86"} />,
    );
    expect(container.querySelectorAll("strong")).toHaveLength(2);
    expect(container.querySelector("strong")?.textContent).toBe("Rolex Datejust");
    expect(container.querySelectorAll("ol > li")).toHaveLength(2);
    expect(container.textContent).not.toContain("**");
  });

  it("renders bullets and keeps plain line breaks", () => {
    const { container } = render(<Markdown text={"Baris satu\nBaris dua\n\n- a\n- b"} />);
    expect(container.querySelector("br")).not.toBeNull();
    expect(container.querySelectorAll("ul > li")).toHaveLength(2);
  });

  it("does not inject markup from model text", () => {
    const { container } = render(<Markdown text={"<img src=x onerror=alert(1)>"} />);
    expect(container.querySelector("img")).toBeNull();
    expect(container.textContent).toContain("<img");
  });
});
