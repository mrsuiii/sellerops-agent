import { Route, Routes, useLocation } from "react-router";
import { SiteHeader } from "./components/site-header";
import NotFound from "./pages/NotFound";
import ProductPage from "./pages/shop/ProductPage";
import ShopPage from "./pages/shop/ShopPage";
import SellerPage from "./pages/seller/SellerPage";
import HelpPage from "./pages/help/HelpPage";
import { AgentLauncher } from "./components/agent-launcher";
import { HelpPopup } from "./components/help-popup";
import { useCallback, useState } from "react";

export default function App() {
  const { pathname } = useLocation();
  const buyerHelpHere = pathname === "/bantuan" || pathname.startsWith("/seller");
  const [helpOpen, setHelpOpen] = useState(false);
  const closeHelp = useCallback(() => setHelpOpen(false), []);
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader />
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 pt-6 pb-20 sm:px-6 sm:pt-10">
        <Routes>
          <Route index element={<ShopPage />} />
          <Route path="p/:id" element={<ProductPage />} />
          <Route path="bantuan" element={<HelpPage />} />
          <Route path="seller" element={<SellerPage />} />
          <Route path="seller/:id" element={<SellerPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      {!buyerHelpHere && (
        <>
          <HelpPopup open={helpOpen} onClose={closeHelp} />
          <AgentLauncher
            label="Asisten Kala"
            hint="Tanya soal pengiriman, retur, ukuran, dan pembayaran"
            onClick={() => setHelpOpen((open) => !open)}
          />
        </>
      )}
      <footer className="border-t border-line/70 py-6 text-center text-xs text-muted">
        Kala Studio · demo SellerOps. Tidak ada pembayaran sungguhan.
      </footer>
    </div>
  );
}
