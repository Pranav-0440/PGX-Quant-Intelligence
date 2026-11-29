"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  api,
  BacktestSummary,
  DatasetInfo,
  StrategyInfo,
} from "@/services/api";
import { formatIST, formatNum, formatPct, formatUsd } from "@/lib/format";

export default function BacktestPage() {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [strategies, setStrategies] = useState<StrategyInfo[]>([]);
  const [runs, setRuns] = useState<BacktestSummary[]>([]);

  const [symbol, setSymbol] = useState("BTCUSDT");
  const [timeframe, setTimeframe] = useState("1h");
  const [start, setStart] = useState("2023-01-01");
  const [end, setEnd] = useState("2026-11-01");
  const [strategy, setStrategy] = useState("ema_crossover");
  const [params, setParams] = useState<Record<string, number>>({
    fast: 9,
    slow: 21,
    trend_filter: 0,
    adx_min: 0,
  });

  const [initialCapital, setInitialCapital] = useState(10000);
  const [feeRate, setFeeRate] = useState(0.001);
  const [slippage, setSlippage] = useState(0.0005);
  const [riskPerTrade, setRiskPerTrade] = useState(0.01);
  const [stopLoss, setStopLoss] = useState(0.02);
  const [takeProfit, setTakeProfit] = useState(0.04);

  const [submitting, setSubmitting] = useState(false);
  const [activeRunId, setActiveRunId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshRuns = () => {
    api.listBacktests().then(setRuns).catch(() => {});
  };

  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => {});
    api.strategies().then((list) => {
      setStrategies(list);
      const first = list.find((s) => s.name === "ema_crossover") || list[0];
      if (first) {
        setStrategy(first.name);
        setParams({ ...first.defaults });
      }
    }).catch(() => {});
    refreshRuns();
  }, []);

  useEffect(() => {
    if (activeRunId === null) return;
    const timer = setInterval(async () => {
      try {
        const detail = await api.getBacktest(activeRunId);
        if (detail.status === "done" || detail.status === "failed") {
          setActiveRunId(null);
          setSubmitting(false);
          if (detail.status === "failed") {
            setError(detail.error_message || "Backtest failed");
          }
          refreshRuns();
        }
      } catch {
        // retry on next tick
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [activeRunId]);

  const currentStrat = strategies.find((s) => s.name === strategy);
  const activeDataset = datasets.find(
    (d) => d.symbol === symbol && d.timeframe === timeframe && d.tier === "historical"
  ) || datasets.find((d) => d.symbol === symbol && d.timeframe === timeframe);

  const handleStrategyChange = (name: string) => {
    setStrategy(name);
    const found = strategies.find((s) => s.name === name);
    if (found) setParams({ ...found.defaults });
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const res = await api.startBacktest({
        strategy,
        params,
        symbol,
        timeframe,
        start: `${start}T00:00:00Z`,
        end: `${end}T23:59:59Z`,
        initial_capital: initialCapital,
        fee_rate: feeRate,
        slippage,
        risk_per_trade: riskPerTrade,
        stop_loss: stopLoss,
        take_profit: takeProfit,
        max_exposure: 1.0,
      });
      setActiveRunId(res.id);
      refreshRuns();
    } catch (err) {
      setSubmitting(false);
      setError(err instanceof Error ? err.message : "Failed to start backtest");
    }
  };

  const uniqueSymbols = Array.from(new Set(datasets.map((d) => d.symbol)));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Backtest Runner</h1>
          <p className="text-sm text-slate-400">
            Causal bar-close signal evaluation with next-bar open execution, stop-first priority, and conservative costs.
          </p>
        </div>
        {activeDataset ? (
          <div className="rounded-lg border border-slate-800 bg-[#0f1520] px-4 py-2 text-xs">
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${
                  activeDataset.validation.ok ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              <span className="font-semibold text-slate-200">
                Data Quality ({activeDataset.tier}): {activeDataset.rows.toLocaleString()} bars
              </span>
            </div>
            <div className="mt-0.5 text-slate-400 tabular-nums">
              Dups: {activeDataset.validation.duplicates} · Missing:{" "}
              {activeDataset.validation.missing} · Invalid OHLC:{" "}
              {activeDataset.validation.invalid_ohlc} · Outliers:{" "}
              {activeDataset.validation.outliers}
            </div>
          </div>
        ) : null}
      </div>

      <form
        onSubmit={handleSubmit}
        className="grid gap-6 rounded-lg border border-slate-800 bg-[#0f1520] p-6 lg:grid-cols-3"
      >
        <div className="space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Market & Window
          </h2>
          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs text-slate-300">
              Symbol
              <select
                value={symbol}
                onChange={(e) => setSymbol(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
              >
                {(uniqueSymbols.length ? uniqueSymbols : ["BTCUSDT", "ETHUSDT"]).map((sym) => (
                  <option key={sym} value={sym}>
                    {sym}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-xs text-slate-300">
              Timeframe
              <select
                value={timeframe}
                onChange={(e) => setTimeframe(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
              >
                <option value="1h">1h</option>
              </select>
            </label>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs text-slate-300">
              Start (UTC)
              <input
                type="date"
                value={start}
                onChange={(e) => setStart(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
              />
            </label>
            <label className="block text-xs text-slate-300">
              End (UTC)
              <input
                type="date"
                value={end}
                onChange={(e) => setEnd(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
              />
            </label>
          </div>
        </div>

        <div className="space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Strategy & Whitelisted Params
          </h2>
          <label className="block text-xs text-slate-300">
            Strategy
            <select
              value={strategy}
              onChange={(e) => handleStrategyChange(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
            >
              {strategies.map((s) => (
                <option key={s.name} value={s.name}>
                  {s.name} (v{s.version})
                </option>
              ))}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            {currentStrat &&
              Object.entries(currentStrat.params).map(([k, spec]) => (
                <label key={k} className="block text-xs text-slate-300">
                  {k} [{spec.min}..{spec.max}]
                  <input
                    type="number"
                    step={spec.type === "float" ? "0.5" : "1"}
                    min={spec.min}
                    max={spec.max}
                    value={params[k] ?? spec.default}
                    onChange={(e) =>
                      setParams((prev) => ({
                        ...prev,
                        [k]: Number(e.target.value),
                      }))
                    }
                    className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
                  />
                </label>
              ))}
          </div>
        </div>

        <div className="space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Execution & Risk Model
          </h2>
          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs text-slate-300">
              Capital ($)
              <input
                type="number"
                value={initialCapital}
                onChange={(e) => setInitialCapital(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Risk / Trade
              <input
                type="number"
                step="0.005"
                value={riskPerTrade}
                onChange={(e) => setRiskPerTrade(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Fee Rate (side)
              <input
                type="number"
                step="0.0005"
                value={feeRate}
                onChange={(e) => setFeeRate(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Adverse Slippage
              <input
                type="number"
                step="0.0005"
                value={slippage}
                onChange={(e) => setSlippage(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Stop Loss
              <input
                type="number"
                step="0.005"
                value={stopLoss}
                onChange={(e) => setStopLoss(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Take Profit
              <input
                type="number"
                step="0.005"
                value={takeProfit}
                onChange={(e) => setTakeProfit(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white tabular-nums"
              />
            </label>
          </div>
          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-md bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {submitting ? `Running Backtest #${activeRunId ?? ""}...` : "Run Backtest"}
          </button>
          {error ? (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
              {error}
            </div>
          ) : null}
        </div>
      </form>

      <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-6">
        <h2 className="mb-4 text-base font-semibold text-white">Recent Backtest Runs</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Strategy</th>
                <th className="py-2 pr-3">Symbol</th>
                <th className="py-2 pr-3">Params</th>
                <th className="py-2 pr-3 text-right">Return</th>
                <th className="py-2 pr-3 text-right">Sharpe</th>
                <th className="py-2 pr-3 text-right">MDD</th>
                <th className="py-2 pr-3 text-right">Trades</th>
                <th className="py-2 pr-3">Created (IST)</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 tabular-nums">
              {runs.map((r) => (
                <tr key={r.id} className="hover:bg-slate-900/50">
                  <td className="py-2.5 pr-3 font-mono text-slate-300">#{r.id}</td>
                  <td className="py-2.5 pr-3">
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                        r.status === "done"
                          ? "bg-emerald-500/15 text-emerald-400"
                          : r.status === "failed"
                          ? "bg-rose-500/15 text-rose-400"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {r.status}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 font-medium text-white">{r.strategy}</td>
                  <td className="py-2.5 pr-3 text-slate-300">
                    {r.symbol} {r.timeframe}
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-400">
                    {JSON.stringify(r.params)}
                  </td>
                  <td
                    className={`py-2.5 pr-3 text-right font-medium ${
                      (r.metrics?.return_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {r.metrics ? formatPct(r.metrics.return_pct) : "—"}
                  </td>
                  <td className="py-2.5 pr-3 text-right text-slate-200">
                    {r.metrics ? formatNum(r.metrics.sharpe) : "—"}
                  </td>
                  <td className="py-2.5 pr-3 text-right text-rose-300">
                    {r.metrics ? formatPct(r.metrics.max_drawdown) : "—"}
                  </td>
                  <td className="py-2.5 pr-3 text-right text-slate-300">
                    {r.metrics ? r.metrics.n_trades : "—"}
                  </td>
                  <td className="py-2.5 pr-3 text-slate-400">{formatIST(r.created_at)}</td>
                  <td className="py-2.5">
                    <Link
                      href={`/results?id=${r.id}`}
                      className="text-emerald-400 hover:underline"
                    >
                      Inspect
                    </Link>
                  </td>
                </tr>
              ))}
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={11} className="py-6 text-center text-slate-500">
                    No backtest runs yet. Configure parameters above and click Run Backtest.
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
