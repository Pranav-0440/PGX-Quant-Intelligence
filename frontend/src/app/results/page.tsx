"use client";

import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { EquityChart } from "@/components/EquityChart";
import { formatIST, formatNum, formatPct, formatUsd } from "@/lib/format";
import { api, BacktestDetail, BacktestSummary, TradeItem } from "@/services/api";

function ResultsContent() {
  const searchParams = useSearchParams();
  const initialIdParam = searchParams.get("id");

  const [runs, setRuns] = useState<BacktestSummary[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(
    initialIdParam ? Number(initialIdParam) : null
  );
  const [detail, setDetail] = useState<BacktestDetail | null>(null);
  const [selectedTrade, setSelectedTrade] = useState<TradeItem | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .listBacktests()
      .then((list) => {
        setRuns(list);
        if (!selectedId) {
          const done = list.find((r) => r.status === "done") || list[0];
          if (done) setSelectedId(done.id);
        }
      })
      .catch(() => {});
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    setSelectedTrade(null);
    api
      .getBacktest(selectedId)
      .then(setDetail)
      .catch(() => setDetail(null))
      .finally(() => setLoading(false));
  }, [selectedId]);

  const m = detail?.metrics;
  const regStats = m?.extras?.regime_stats;
  const stress = m?.extras?.stress;
  const sig = m?.extras?.edge_significance;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Backtest Results</h1>
          <p className="text-sm text-slate-400">
            Performance metrics, equity/drawdown curve, regime decomposition, and trade-level audit.
          </p>
        </div>
        <select
          value={selectedId ?? ""}
          onChange={(e) => setSelectedId(Number(e.target.value))}
          className="rounded border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
        >
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              #{r.id} · {r.strategy} · {r.symbol} ({r.status})
            </option>
          ))}
        </select>
      </div>

      {loading ? (
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-8 text-center text-sm text-slate-400">
          Loading backtest run...
        </div>
      ) : !detail ? (
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-8 text-center text-sm text-slate-400">
          No backtest run selected. Start one on the Backtest page first.
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#0f1520] px-4 py-3 text-xs text-slate-400">
            <div className="flex flex-wrap gap-4">
              <span>
                <strong className="text-slate-200">{detail.strategy}</strong> v
                {detail.strategy_version}
              </span>
              <span>
                {detail.symbol} {detail.timeframe}
              </span>
              <span>Params: {JSON.stringify(detail.params)}</span>
            </div>
            <div className="flex flex-wrap gap-3 font-mono text-[11px]">
              <span>engine {detail.engine_version}</span>
              <span>data:{detail.dataset_hash?.slice(0, 10) ?? "—"}</span>
              <span>cfg:{detail.config_hash.slice(0, 10)}</span>
            </div>
          </div>

          {m ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: "Net PnL", val: formatUsd(m.net_pnl), positive: m.net_pnl >= 0 },
                { label: "Return", val: formatPct(m.return_pct), positive: m.return_pct >= 0 },
                { label: "Sharpe", val: formatNum(m.sharpe), positive: m.sharpe > 0 },
                { label: "Sortino", val: formatNum(m.sortino), positive: m.sortino > 0 },
                { label: "Max Drawdown", val: formatPct(m.max_drawdown), positive: false },
                { label: "Win Rate", val: formatPct(m.win_rate), positive: m.win_rate >= 0.5 },
                { label: "Profit Factor", val: formatNum(m.profit_factor), positive: (m.profit_factor ?? 0) > 1 },
                { label: "Expectancy", val: formatUsd(m.expectancy), positive: m.expectancy > 0 },
                { label: "Avg R", val: `${formatNum(m.avg_r)}R`, positive: m.avg_r > 0 },
                { label: "Trades", val: String(m.n_trades), positive: true },
                { label: "Total Fees", val: formatUsd(m.total_fees), positive: false },
                { label: "Exposure", val: formatPct(m.exposure), positive: true },
              ].map((card) => (
                <div
                  key={card.label}
                  className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5"
                >
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">
                    {card.label}
                  </div>
                  <div
                    className={`mt-1 text-lg font-semibold tabular-nums ${
                      card.label === "Max Drawdown" || card.label === "Total Fees"
                        ? "text-rose-300"
                        : card.label === "Trades" || card.label === "Exposure"
                        ? "text-slate-100"
                        : card.positive
                        ? "text-emerald-400"
                        : "text-rose-400"
                    }`}
                  >
                    {card.val}
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          <EquityChart points={detail.equity_curve} title="Simulated Equity & Drawdown" />

          <div className="grid gap-6 lg:grid-cols-2">
            {regStats ? (
              <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5">
                <h3 className="mb-3 text-sm font-semibold text-white">
                  Causal Regime Performance
                </h3>
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="py-2">Regime</th>
                      <th className="py-2 text-right">Trades</th>
                      <th className="py-2 text-right">Win Rate</th>
                      <th className="py-2 text-right">Expectancy</th>
                      <th className="py-2 text-right">Net PnL</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {Object.entries(regStats).map(([reg, st]) => (
                      <tr key={reg}>
                        <td className="py-2 font-mono text-slate-200">{reg}</td>
                        <td className="py-2 text-right text-slate-300">{st.n_trades}</td>
                        <td className="py-2 text-right text-slate-300">
                          {formatPct(st.win_rate)}
                        </td>
                        <td
                          className={`py-2 text-right ${
                            st.expectancy >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {formatUsd(st.expectancy)}
                        </td>
                        <td
                          className={`py-2 text-right ${
                            st.net_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {formatUsd(st.net_pnl)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}

            {stress ? (
              <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5 space-y-4">
                <h3 className="text-sm font-semibold text-white">
                  Cost Stress & Edge Significance
                </h3>
                <div className="grid grid-cols-3 gap-3 text-xs tabular-nums">
                  {(["cost_x1", "cost_x2", "cost_x3"] as const).map((k) => {
                    const c = stress[k];
                    return (
                      <div key={k} className="rounded border border-slate-800 bg-slate-900/60 p-3">
                        <div className="font-mono text-slate-400">{k.replace("cost_", "")} Costs</div>
                        <div className="mt-1 text-sm font-semibold text-white">
                          Sharpe {formatNum(c?.sharpe)}
                        </div>
                        <div className="text-slate-400">
                          Return {formatPct(c?.return_pct)}
                        </div>
                      </div>
                    );
                  })}
                </div>
                {sig ? (
                  <div className="rounded border border-slate-800 bg-slate-900/60 p-3 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-300">
                        Bootstrap 95% CI (Mean Trade Return)
                      </span>
                      <span
                        className={`rounded px-2 py-0.5 font-mono ${
                          sig.significant
                            ? "bg-emerald-500/15 text-emerald-400"
                            : "bg-amber-500/15 text-amber-300"
                        }`}
                      >
                        {sig.significant ? "SIGNIFICANT (>0)" : "INCLUDES ZERO"}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-slate-400 tabular-nums">
                      Mean: {formatPct(sig.mean)} · CI95: [{formatPct(sig.ci95[0])},{" "}
                      {formatPct(sig.ci95[1])}]
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>

          {selectedTrade ? (
            <div className="rounded-lg border border-emerald-500/40 bg-[#0f1520] p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-emerald-400">
                  Trade Inspector · #{selectedTrade.id}
                </h3>
                <button
                  type="button"
                  onClick={() => setSelectedTrade(null)}
                  className="text-xs text-slate-400 hover:text-white"
                >
                  Close
                </button>
              </div>
              <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4 tabular-nums">
                <div>
                  <span className="text-slate-400">Entry (IST): </span>
                  <span className="text-slate-100">{formatIST(selectedTrade.entry_ts)}</span>
                </div>
                <div>
                  <span className="text-slate-400">Exit (IST): </span>
                  <span className="text-slate-100">{formatIST(selectedTrade.exit_ts)}</span>
                </div>
                <div>
                  <span className="text-slate-400">Fill In / Out: </span>
                  <span className="text-slate-100">
                    {selectedTrade.entry.toFixed(2)} → {selectedTrade.exit.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Exit Reason: </span>
                  <span className="font-mono text-amber-300">{selectedTrade.reason}</span>
                </div>
                <div>
                  <span className="text-slate-400">Qty: </span>
                  <span className="text-slate-100">{selectedTrade.qty.toFixed(6)}</span>
                </div>
                <div>
                  <span className="text-slate-400">Total Fees: </span>
                  <span className="text-rose-300">{formatUsd(selectedTrade.fees)}</span>
                </div>
                <div>
                  <span className="text-slate-400">Net PnL / R: </span>
                  <span
                    className={
                      selectedTrade.pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                    }
                  >
                    {formatUsd(selectedTrade.pnl)} ({selectedTrade.r_multiple.toFixed(2)}R)
                  </span>
                </div>
                <div>
                  <span className="text-slate-400">Entry Regime: </span>
                  <span className="font-mono text-slate-200">
                    {selectedTrade.regime_trend} / {selectedTrade.regime_vol}
                  </span>
                </div>
              </div>
            </div>
          ) : null}

          <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">
                Trades ({detail.trades.length}) — click any row to inspect
              </h3>
            </div>
            <div className="max-h-[420px] overflow-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="sticky top-0 border-b border-slate-800 bg-[#0f1520] text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Entry (IST)</th>
                    <th className="py-2 pr-3">Exit (IST)</th>
                    <th className="py-2 pr-3 text-right">Entry</th>
                    <th className="py-2 pr-3 text-right">Exit</th>
                    <th className="py-2 pr-3 text-right">Fees</th>
                    <th className="py-2 pr-3 text-right">PnL</th>
                    <th className="py-2 pr-3 text-right">R</th>
                    <th className="py-2 pr-3">Reason</th>
                    <th className="py-2">Regime</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {detail.trades.map((t) => (
                    <tr
                      key={t.id}
                      onClick={() => setSelectedTrade(t)}
                      className={`cursor-pointer hover:bg-slate-800/60 ${
                        selectedTrade?.id === t.id ? "bg-slate-800/80" : ""
                      }`}
                    >
                      <td className="py-2 pr-3 text-slate-300">{formatIST(t.entry_ts)}</td>
                      <td className="py-2 pr-3 text-slate-300">{formatIST(t.exit_ts)}</td>
                      <td className="py-2 pr-3 text-right text-slate-200">{t.entry.toFixed(2)}</td>
                      <td className="py-2 pr-3 text-right text-slate-200">{t.exit.toFixed(2)}</td>
                      <td className="py-2 pr-3 text-right text-rose-300">{formatUsd(t.fees)}</td>
                      <td
                        className={`py-2 pr-3 text-right font-medium ${
                          t.pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {formatUsd(t.pnl)}
                      </td>
                      <td className="py-2 pr-3 text-right text-slate-300">
                        {t.r_multiple.toFixed(2)}R
                      </td>
                      <td className="py-2 pr-3 font-mono text-slate-300">{t.reason}</td>
                      <td className="py-2 font-mono text-slate-400">
                        {t.regime_trend}/{t.regime_vol}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default function ResultsPage() {
  return (
    <Suspense
      fallback={
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-8 text-center text-sm text-slate-400">
          Loading results...
        </div>
      }
    >
      <ResultsContent />
    </Suspense>
  );
}
