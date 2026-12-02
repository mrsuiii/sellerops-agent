import { expect, test } from "@playwright/test";

// The e2e server runs without a model (SELLEROPS_APPROVAL_FAKE=1): the help assistant answers
// with the top search result, so the page is checked end to end without any LLM call.

test("bantuan: pertanyaan dijawab dengan sumber dan proses pencarian", async ({ page }) => {
  await page.goto("/bantuan");
  await page.getByRole("textbox", { name: "Pertanyaanmu" }).fill("Berapa batas waktu retur?");
  await page.getByRole("textbox", { name: "Pertanyaanmu" }).press("Enter");

  await expect(page.getByText("Mode demo: tanpa model AI")).toBeVisible();
  await expect(page.getByText("Retur dan tukar barang").first()).toBeVisible();
  await page.getByText("lihat kutipan").first().click();
  await expect(page.getByText("7 hari", { exact: false }).first()).toBeVisible();
  await expect(page.getByText(/Proses agent: 1 pencarian/)).toBeVisible();
});

test("bantuan: contoh pertanyaan bisa diklik", async ({ page }) => {
  await page.goto("/bantuan");
  await page.getByRole("button", { name: "Apakah bisa bayar pakai COD?" }).click();
  await expect(page.getByRole("button", { name: "Kirim" })).toBeVisible();
  await expect(page.getByText("Pembayaran").first()).toBeVisible();
});

test("pemilih peran: pindah antara pembeli dan seller", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Pembeli", exact: true })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Seller", exact: true }).click();
  await expect(page).toHaveURL(/\/seller$/);
  await expect(page.getByRole("button", { name: "Seller", exact: true })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Pembeli", exact: true }).click();
  await expect(page).toHaveURL(/\/$/);
});

test("popup asisten: robot membuka chat kecil di pojok, bisa bertanya dan ditutup", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /^Asisten Kala\./ }).click();
  const popup = page.getByRole("dialog", { name: "Asisten Kala" });
  await expect(popup).toBeVisible();
  await popup.getByRole("textbox", { name: "Pertanyaanmu" }).fill("Berapa batas waktu retur?");
  await popup.getByRole("textbox", { name: "Pertanyaanmu" }).press("Enter");
  await expect(popup.getByText("Retur dan tukar barang").first()).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(popup).toHaveCount(0);
});
