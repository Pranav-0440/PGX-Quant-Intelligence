"use client";

import { useEffect, useState } from "react";
import { EquityChart } from "@/components/EquityChart";
import { formatIST, formatNum, formatPct } from "@/lib/format";
import { api, BacktestDetail, BacktestSummary, OptimizationOut } from "@/services/api";

const GRID_PRESETS: Record<string, string> = {
  ema_crossover: JSON.stringify({ fast: [7, 9, 12], slow: [21, 34, 50], adx_min: [0, 25] }, null, 2),
  rsi_reversal: JSON.stringify({ oversold: [25, 30, 35], overbought: [65, 70, 75], adx_min: [0, 20] }, null, 2),
  macd_trend: JSON.stringify({ fast: [8, 12], slow: [21, 26], signal: [9, 12], adx_min: [0, 25] }, null, 2),
  bollinger_reversion: JSON.stringify({ period: [15, 20, 30], std_dev: [1.5, 2.0, 2.5], adx_min: [0, 20] }, null, 2),
};

export default function ValidationPage() {
  const [opts, setOpts] = useState<OptimizationOut[]>([]);
  const [selectedOpt, setSelectedOpt] = useState<OptimizationOut | null>(null);
  const [runs, setRuns] = useState<BacktestSummary[]>([]);
  const [mcDetail, setMcDetail] = useState<BacktestDetail | null>(null);

  const [strategy, setStrategy] = useState("ema_crossover");
  const [symbol, setSymbol] = useState("BTCUSDT");
  const [gridText, setGridText] = useState(GRID_PRESETS.ema_crossover);
  const [trainBars, setTrainBars] = useState(2500);
  const [testBars, setTestBars] = useState(800);
  const [purgeBars, setPurgeBars] = useState(24);
  const [minTrades, setMinTrades] = useState(15);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listOptimizations().then((list) => {
      setOpts(list);
      if (list[0]) setSelectedOpt(list[0]);
    }).catch(() => {});

    api.listBacktests().then((list) => {
      const doneRuns = list.filter((r) => r.status === "done");
      setRuns(doneRuns);
      if (doneRuns[0]) {
        api.getBacktest(doneRuns[0].id).then(setMcDetail).catch(() => {});
      }
    }).catch(() => {});
  }, []);

  const handleRunWF = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setRunning(true);
    try {
      const parsedGrid = JSON.parse(gridText) as Record<string, number[]>;
      const res = await api.runWalkForward({
        strategy,
        symbol,
        timeframe: "1h",
        start: "2023-01-01T00:00:00Z",
        end: "2026-11-01T23:59:59Z",
        param_grid: parsedGrid,
        train_bars: trainBars,
        test_bars: testBars,
        purge_bars: purgeBars,
        min_trades: minTrades,
      });
      setSelectedOpt(res);
      setOpts((prev) => [res, ...prev]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Walk-forward failed");
    } finally {
      setRunning(false);
    }
  };

  const hm = selectedOpt?.heatmap;
  const verdict = selectedOpt?.verdict;
  const mc = mcDetail?.metrics?.extras?.monte_carlo;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Walk-Forward & Robustness Validation</h1>
          <p className="text-sm text-slate-400">
            Rolling purged folds, trial-count penalty, sensitivity plateaus, Monte Carlo resampling, and 8-point verdict gate.
          </p>
        </div>
        {opts.length > 0 ? (
          <select
            value={selectedOpt?.id ?? ""}
            onChange={(e) => {
              const f = opts.find((o) => o.id === Number(e.target.value));
              if (f) setSelectedOpt(f);
            }}
            className="rounded border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
          >
            {opts.map((o) => (
              <option key={o.id} value={o.id}>
                WF #{o.id} · {o.strategy} · {o.symbol} ({o.verdict?.label ?? o.status})
              </option>
            ))}
          </select>
        ) : null}
      </div>

      <form
        onSubmit={handleRunWF}
        className="grid gap-4 rounded-lg border border-slate-800 bg-[#0f1520] p-5 lg:grid-cols-4"
      >
        <div className="space-y-3">
          <label className="block text-xs text-slate-300">
            Strategy
            <select
              value={strategy}
              onChange={(e) => {
                setStrategy(e.target.value);
                setGridText(GRID_PRESETS[e.target.value] || "{}");
              }}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
            >
              {Object.keys(GRID_PRESETS).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-xs text-slate-300">
            Symbol
            <select
              value={symbol}
              onChange={(e) => setSymbol(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-sm text-white"
            >
              <option value="BTCUSDT">BTCUSDT</option>
              <option value="ETHUSDT">ETHUSDT</option>
            </select>
          </label>
        </div>

        <div className="lg:col-span-2">
          <label className="block text-xs text-slate-300">
            Parameter Grid (JSON)
            <textarea
              rows={5}
              value={gridText}
              onChange={(e) => setGridText(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-900 p-2 font-mono text-xs text-slate-100"
            />
          </label>
        </div>

        <div className="space-y-2.5">
          <div className="grid grid-cols-2 gap-2">
            <label className="block text-xs text-slate-300">
              Train Bars
              <input
                type="number"
                value={trainBars}
                onChange={(e) => setTrainBars(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Test Bars
              <input
                type="number"
                value={testBars}
                onChange={(e) => setTestBars(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Purge Bars
              <input
                type="number"
                value={purgeBars}
                onChange={(e) => setPurgeBars(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-white tabular-nums"
              />
            </label>
            <label className="block text-xs text-slate-300">
              Min Trades
              <input
                type="number"
                value={minTrades}
                onChange={(e) => setMinTrades(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-white tabular-nums"
              />
            </label>
          </div>
          <button
            type="submit"
            disabled={running}
            className="w-full rounded-md bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {running ? "Running Walk-Forward..." : "Run Walk-Forward"}
          </button>
          {error ? (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">
              {error}
            </div>
          ) : null}
        </div>
      </form>

      {selectedOpt && selectedOpt.status === "done" ? (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Trials Tested</div>
              <div className="mt-1 text-lg font-semibold text-white tabular-nums">
                {selectedOpt.trials_count} configs
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Efficiency (OOS/IS)</div>
              <div
                className={`mt-1 text-lg font-semibold tabular-nums ${
                  (selectedOpt.efficiency_ratio ?? 0) < 0.5
                    ? "text-rose-400"
                    : "text-emerald-400"
                }`}
              >
                {formatNum(selectedOpt.efficiency_ratio)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">IS → OOS Sharpe</div>
              <div className="mt-1 text-lg font-semibold text-slate-100 tabular-nums">
                {formatNum(selectedOpt.is_sharpe)} → {formatNum(selectedOpt.oos_sharpe)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Fold Consistency</div>
              <div className="mt-1 text-lg font-semibold text-slate-100 tabular-nums">
                {formatPct(selectedOpt.fold_consistency)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Param Stability</div>
              <div className="mt-1 text-lg font-semibold text-slate-100 tabular-nums">
                {formatPct(selectedOpt.param_stability)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-3.5">
              <div className="text-[11px] uppercase text-slate-400">Verdict Gate</div>
              <div
                className={`mt-1 inline-block rounded px-2 py-0.5 font-mono text-sm font-bold ${
                  verdict?.label === "CANDIDATE"
                    ? "bg-emerald-500/20 text-emerald-400"
                    : verdict?.label === "INCONCLUSIVE"
                    ? "bg-amber-500/20 text-amber-300"
                    : "bg-rose-500/20 text-rose-400"
                }`}
              >
                {verdict?.label ?? "—"} ({verdict?.passed}/{verdict?.total})
              </div>
            </div>
          </div>

          {verdict ? (
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5">
              <h3 className="mb-3 text-sm font-semibold text-white">
                Robustness Verdict Checklist (Trials = {verdict.trials})
              </h3>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                {Object.entries(verdict.checks).map(([key, ok]) => (
                  <div
                    key={key}
                    className={`flex items-center justify-between rounded border px-3 py-2 text-xs ${
                      ok
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                        : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                    }`}
                  >
                    <span className="font-mono">{key}</span>
                    <span className="font-semibold">{ok ? "PASS" : "FAIL"}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {selectedOpt.oos_equity ? (
            <EquityChart
              points={selectedOpt.oos_equity}
              title="Stitched Out-of-Sample Equity Curve"
              showDrawdownToggle={false}
            />
          ) : null}

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5">
              <h3 className="mb-3 text-sm font-semibold text-white">
                Walk-Forward Folds ({selectedOpt.folds?.length ?? 0})
              </h3>
              <div className="max-h-[340px] overflow-auto">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="py-2 pr-2">Fold</th>
                      <th className="py-2 pr-2">Test Window (IST)</th>
                      <th className="py-2 pr-2">Chosen Params</th>
                      <th className="py-2 pr-2 text-right">IS Sh</th>
                      <th className="py-2 pr-2 text-right">OOS Sh</th>
                      <th className="py-2 text-right">OOS Ret</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {selectedOpt.folds?.map((f) => (
                      <tr key={f.fold}>
                        <td className="py-2 pr-2 font-mono text-slate-300">#{f.fold}</td>
                        <td className="py-2 pr-2 text-slate-400">
                          {formatIST(f.test_start)} → {formatIST(f.test_end)}
                        </td>
                        <td className="py-2 pr-2 font-mono text-[11px] text-slate-300">
                          {JSON.stringify(f.params)}
                        </td>
                        <td className="py-2 pr-2 text-right text-slate-300">
                          {formatNum(f.train.sharpe)}
                        </td>
                        <td
                          className={`py-2 pr-2 text-right font-medium ${
                            (f.test.sharpe ?? 0) > 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {formatNum(f.test.sharpe)}
                        </td>
                        <td
                          className={`py-2 text-right ${
                            (f.test.return_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {formatPct(f.test.return_pct)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {hm ? (
              <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5">
                <h3 className="mb-3 text-sm font-semibold text-white">
                  2D Sensitivity Heatmap (Sharpe: {hm.y_param} vs {hm.x_param})
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-center text-xs tabular-nums">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-400">
                          {hm.y_param} \ {hm.x_param}
                        </th>
                        {hm.x_values.map((xv) => (
                          <th key={xv} className="p-2 font-mono text-slate-300">
                            {xv}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {hm.y_values.map((yv) => (
                        <tr key={yv}>
                          <td className="p-2 text-left font-mono text-slate-300">{yv}</td>
                          {hm.x_values.map((xv) => {
                            const cell = hm.cells.find((c) => c.x === xv && c.y === yv);
                            const sh = cell?.sharpe ?? null;
                            const bg =
                              sh === null
                                ? "bg-slate-900 text-slate-600"
                                : sh >= 1.0
                                ? "bg-emerald-500/30 text-emerald-200"
                                : sh > 0
                                ? "bg-emerald-500/15 text-emerald-300"
                                : "bg-rose-500/20 text-rose-300";
                            return (
                              <td key={`${xv}-${yv}`} className={`border border-slate-800 p-2 font-mono ${bg}`}>
                                {sh === null ? "N/A" : sh.toFixed(2)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}
          </div>
        </>
      ) : selectedOpt?.status === "failed" ? (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          Walk-forward run failed: {selectedOpt.error_message}
        </div>
      ) : null}

      <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Block-Bootstrap Monte Carlo Distribution
            </h3>
            <p className="text-xs text-amber-300/90">
              {mc?.disclaimer ||
                "Resampled scenarios from historical trades, not predictions."}
            </p>
          </div>
          {runs.length > 0 ? (
            <select
              value={mcDetail?.id ?? ""}
              onChange={(e) => {
                api.getBacktest(Number(e.target.value)).then(setMcDetail).catch(() => {});
              }}
              className="rounded border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-white"
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  Run #{r.id} · {r.strategy} ({r.symbol})
                </option>
              ))}
            </select>
          ) : null}
        </div>

        {mc ? (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7 text-xs tabular-nums">
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Return p05</div>
                <div className="mt-1 font-semibold text-rose-300">{formatPct(mc.final_p05)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Return p50</div>
                <div className="mt-1 font-semibold text-white">{formatPct(mc.final_p50)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Return p95</div>
                <div className="mt-1 font-semibold text-emerald-400">{formatPct(mc.final_p95)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">MDD p50</div>
                <div className="mt-1 font-semibold text-amber-300">{formatPct(mc.mdd_p50)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">MDD p95</div>
                <div className="mt-1 font-semibold text-rose-400">{formatPct(mc.mdd_p95)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Prob(Loss)</div>
                <div className="mt-1 font-semibold text-slate-200">{formatPct(mc.prob_loss)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-slate-400">Sims / Block</div>
                <div className="mt-1 font-semibold text-slate-200">
                  {mc.n_sims} / {mc.block}
                </div>
              </div>
            </div>

            <div className="grid gap-4 md:grid-cols-2">
              {([
                { title: "Resampled Final Return Distribution", bins: mc.final_histogram, color: "bg-emerald-500/60" },
                { title: "Resampled Max Drawdown Distribution", bins: mc.mdd_histogram, color: "bg-rose-500/60" },
              ] as const).map((hist) => {
                const maxCount = Math.max(1, ...hist.bins.map((b) => b.count));
                return (
                  <div key={hist.title} className="rounded border border-slate-800 bg-slate-900/40 p-3">
                    <div className="mb-2 text-xs font-medium text-slate-300">{hist.title}</div>
                    <div className="flex h-28 items-end gap-1">
                      {hist.bins.map((b, i) => (
                        <div key={i} className="flex flex-1 flex-col items-center gap-1">
                          <div
                            className={`w-full rounded-t ${hist.color}`}
                            style={{ height: `${Math.max(4, (b.count / maxCount) * 100)}%` }}
                            title={`${formatPct(b.bin_start)} to ${formatPct(b.bin_end)}: ${b.count}`}
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        ) : (
          <div className="text-xs text-slate-500">
            Run a backtest first to view its block-bootstrap Monte Carlo distribution.
          </div>
        )}
      </div>
    </div>
  );
}
