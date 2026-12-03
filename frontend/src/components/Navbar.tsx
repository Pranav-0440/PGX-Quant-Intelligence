"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { api, getApiBaseUrl, HealthInfo } from "@/services/api";

const NAV_ITEMS = [
  { href: "/", label: "Backtest" },
  { href: "/results", label: "Results" },
  { href: "/validation", label: "Validation" },
  { href: "/ai-critic", label: "AI Critic" },
];

export function Navbar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  return (
    <header className="border-b border-slate-800 bg-[#0f1520]">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight text-white">
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-xs font-mono text-emerald-400 border border-emerald-500/40">
              PGX
            </span>
            <span>Quant Intelligence</span>
          </Link>
          <nav className="flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const active =
                item.href === "/"
                  ? pathname === "/"
                  : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`rounded-md px-3 py-1.5 text-sm font-medium ${
                    active
                      ? "bg-slate-800 text-white border border-slate-700"
                      : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span>Timestamps: IST (Asia/Kolkata)</span>
          {health ? (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-emerald-400">
              API {health.status} · {health.database} · {health.mock_llm ? "MOCK_LLM" : "LIVE_LLM"}
            </span>
          ) : offline ? (
            <span
              title={`Target backend: ${getApiBaseUrl()}`}
              className="rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 font-mono text-rose-400"
            >
              API offline / waking up
            </span>
          ) : null}
        </div>
      </div>
    </header>
  );
}
