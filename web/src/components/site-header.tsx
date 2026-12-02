import { useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router";
import { ShoppingBag } from "lucide-react";
import { useCart } from "../lib/cart";
import { CartDrawer } from "./cart-drawer";

const navClass = ({ isActive }: { isActive: boolean }) =>
  `rounded-full px-2.5 py-1.5 text-sm transition sm:px-3 ${isActive ? "bg-ink text-paper" : "text-muted hover:text-ink"}`;

/** Two roles, one site: the buyer side (shop, help, cart) and the seller side (approvals, chat). */
export function SiteHeader() {
  const { count } = useCart();
  const [cartOpen, setCartOpen] = useState(false);
  const { pathname } = useLocation();
  const seller = pathname === "/seller" || pathname.startsWith("/seller/");

  return (
    <>
      <header className="sticky top-0 z-40 border-b border-line/70 bg-paper/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3 sm:px-6">
          <Link to="/" className="font-display text-xl tracking-tight" aria-label="Kala Studio, beranda">
            KALA<span className="text-accent">studio</span>
          </Link>
          <RoleSwitch seller={seller} />
          <nav aria-label="Utama" className="flex items-center gap-0.5 sm:gap-1">
            {seller ? (
              <>
                <NavLink to="/seller" end className={navClass}>
                  Antrean caption
                </NavLink>
                <NavLink to="/" end className={navClass}>
                  Lihat toko
                </NavLink>
              </>
            ) : (
              <>
                <NavLink to="/" end className={navClass}>
                  Toko
                </NavLink>
                <NavLink to="/bantuan" className={navClass}>
                  Bantuan
                </NavLink>
                <button
                  type="button"
                  onClick={() => setCartOpen(true)}
                  className="relative ml-2 inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1.5 text-sm hover:border-ink"
                  aria-label={`Keranjang, ${count} barang`}
                >
                  <ShoppingBag size={16} aria-hidden />
                  <span className="hidden sm:inline">Keranjang</span>
                  <span className="tabular-nums" aria-hidden>
                    {count}
                  </span>
                </button>
              </>
            )}
          </nav>
        </div>
      </header>
      <CartDrawer open={cartOpen} onClose={() => setCartOpen(false)} />
    </>
  );
}

function RoleSwitch({ seller }: { seller: boolean }) {
  const navigate = useNavigate();
  const option = (active: boolean) =>
    `rounded-full px-3 py-1 text-xs font-medium transition ${active ? "bg-accent text-paper" : "text-muted hover:text-ink"}`;
  return (
    <div role="group" aria-label="Pilih peran" className="inline-flex items-center rounded-full border border-line bg-surface p-0.5">
      <button type="button" aria-pressed={!seller} className={option(!seller)} onClick={() => navigate("/")}>
        Pembeli
      </button>
      <button type="button" aria-pressed={seller} className={option(seller)} onClick={() => navigate("/seller")}>
        Seller
      </button>
    </div>
  );
}
