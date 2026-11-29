"use client";

import { useEffect, useState } from "react";
import { formatIST, formatNum, formatPct } from "@/lib/format";
import { AIReportOut, api, BacktestSummary } from "@/services/api";

interface CriticJson {
  findings?: Array<{
    claim: string;
    severity: string;
    evidence: Record<string, number>;
  }>;
  proposals?: Array<{
    rationale: string;
    param_changes: Record<string, number>;
  }>;
  conclusion?: string;
  limitations?: string[];
}

export default function AICriticPage() {
  const [runs, setRuns] = useState<BacktestSummary[]>([]);
  const [reports, setReports] = useState<AIReportOut[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<number | null>(null);
  const [compareRunA, setCompareRunA] = useState<number | null>(null);
  const [compareRunB, setCompareRunB] = useState<number | null>(null);
  const [question, setQuestion] = useState("What caused drawdown and what happens at 2x costs?");
  const [loopStrategy, setLoopStrategy] = useState("ema_crossover");
  const [loopSymbol, setLoopSymbol] = useState("BTCUSDT");

  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = () => {
    api.listBacktests().then((list) => {
      const done = list.filter((r) => r.status === "done");
      setRuns(done);
      if (done[0] && !selectedRunId) setSelectedRunId(done[0].id);
      if (done[0] && !compareRunA) setCompareRunA(done[0].id);
      if (done[1] && !compareRunB) setCompareRunB(done[1].id);
    }).catch(() => {});
    api.listAIReports().then(setReports).catch(() => {});
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleCritic = async () => {
    if (!selectedRunId) return;
    setBusy("critic");
    setError(null);
    try {
      await api.runCritic(selectedRunId);
      loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Critic failed");
    } finally {
      setBusy(null);
    }
  };

  const handleResearchLoop = async () => {
    setBusy("loop");
    setError(null);
    try {
      await api.runResearchLoop({
        strategy: loopStrategy,
        params: {},
        symbol: loopSymbol,
        timeframe: "1h",
        start: "2023-01-01T00:00:00Z",
        end: "2026-11-01T23:59:59Z",
        max_iter: 2,
      });
      loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Research loop failed");
    } finally {
      setBusy(null);
    }
  };

  const handleCompare = async () => {
    if (!compareRunA || !compareRunB) return;
    setBusy("compare");
    setError(null);
    try {
      await api.compareRuns(compareRunA, compareRunB);
      loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed");
    } finally {
      setBusy(null);
    }
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedRunId || !question.trim()) return;
    setBusy("ask");
    setError(null);
    try {
      await api.askRun(selectedRunId, question);
      loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Q&A failed");
    } finally {
      setBusy(null);
    }
  };

  const criticReports = reports.filter((r) => r.report_type === "critic");
  const loopSteps = reports.filter((r) => r.report_type === "research_step");
  const qaAndCompare = reports.filter(
    (r) => r.report_type === "qa" || r.report_type === "comparison"
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">AI Critic & Verified Research Loop</h1>
        <p className="text-sm text-slate-400">
          Every claim cites a verified evidence ID; parameter proposals are whitelisted and judged by code-owned walk-forward rules.
        </p>
      </div>

      {error ? (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          {error}
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">1. Critique a Backtest Run</h2>
          <select
            value={selectedRunId ?? ""}
            onChange={(e) => setSelectedRunId(Number(e.target.value))}
            className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white"
          >
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                Run #{r.id} · {r.strategy} · {r.symbol}
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={!selectedRunId || busy !== null}
            onClick={handleCritic}
            className="w-full rounded bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {busy === "critic" ? "Analyzing..." : "Generate Verified Critic"}
          </button>

          <form onSubmit={handleAsk} className="space-y-2 border-t border-slate-800 pt-3">
            <label className="block text-xs text-slate-300">Ask About Selected Run</label>
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
            />
            <button
              type="submit"
              disabled={!selectedRunId || busy !== null}
              className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              {busy === "ask" ? "Answering..." : "Ask (Verified Evidence Only)"}
            </button>
          </form>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">2. Autonomous Research Loop</h2>
          <div className="grid grid-cols-2 gap-2">
            <select
              value={loopStrategy}
              onChange={(e) => setLoopStrategy(e.target.value)}
              className="rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white"
            >
              <option value="ema_crossover">ema_crossover</option>
              <option value="rsi_reversal">rsi_reversal</option>
              <option value="macd_trend">macd_trend</option>
              <option value="bollinger_reversion">bollinger_reversion</option>
            </select>
            <select
              value={loopSymbol}
              onChange={(e) => setLoopSymbol(e.target.value)}
              className="rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white"
            >
              <option value="BTCUSDT">BTCUSDT</option>
              <option value="ETHUSDT">ETHUSDT</option>
            </select>
          </div>
          <p className="text-xs text-slate-400">
            Runs baseline WF → Critic proposes whitelisted param filter → Independent WF evaluates → Python code accepts only if OOS Sharpe improves &gt; 0.1 without higher MDD.
          </p>
          <button
            type="button"
            disabled={busy !== null}
            onClick={handleResearchLoop}
            className="w-full rounded bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy === "loop" ? "Running Research Loop..." : "Run Research Loop (2 Iterations)"}
          </button>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">3. Compare Two Runs</h2>
          <div className="space-y-2">
            <select
              value={compareRunA ?? ""}
              onChange={(e) => setCompareRunA(Number(e.target.value))}
              className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white"
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  Run A: #{r.id} · {r.strategy}
                </option>
              ))}
            </select>
            <select
              value={compareRunB ?? ""}
              onChange={(e) => setCompareRunB(Number(e.target.value))}
              className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white"
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  Run B: #{r.id} · {r.strategy}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            disabled={!compareRunA || !compareRunB || busy !== null}
            onClick={handleCompare}
            className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-700 disabled:opacity-50"
          >
            {busy === "compare" ? "Comparing..." : "Compare Reports"}
          </button>
        </div>
      </div>

      {criticReports.length > 0 ? (
        <div className="space-y-4">
          <h2 className="text-base font-semibold text-white">Verified Critic Findings</h2>
          {criticReports.slice(0, 3).map((item) => {
            const cr = item.report as unknown as CriticJson;
            return (
              <div
                key={item.id}
                className="rounded-lg border border-slate-800 bg-[#0f1520] p-5 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                  <span>
                    Report #{item.id} · Run #{item.run_id} ·{" "}
                    <strong className="text-slate-200">{item.strategy}</strong>
                  </span>
                  <span>{formatIST(item.created_at)}</span>
                </div>

                <div className="space-y-2.5">
                  {cr.findings?.map((f, idx) => (
                    <div
                      key={idx}
                      className="rounded border border-slate-800 bg-slate-900/60 p-3 space-y-2"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <p className="text-sm text-slate-100">{f.claim}</p>
                        <span
                          className={`shrink-0 rounded px-2 py-0.5 font-mono text-[11px] uppercase ${
                            f.severity === "high"
                              ? "bg-rose-500/20 text-rose-300"
                              : f.severity === "medium"
                              ? "bg-amber-500/20 text-amber-300"
                              : "bg-slate-700 text-slate-300"
                          }`}
                        >
                          {f.severity}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {Object.entries(f.evidence).map(([ek, ev]) => (
                          <span
                            key={ek}
                            className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300"
                          >
                            {ek}: {Number(ev).toFixed(4)}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>

                {cr.proposals && cr.proposals.length > 0 ? (
                  <div className="space-y-2">
                    <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Whitelisted Proposals
                    </div>
                    {cr.proposals.map((p, idx) => (
                      <div
                        key={idx}
                        className="rounded border border-indigo-500/30 bg-indigo-500/10 p-3 text-xs"
                      >
                        <div className="font-mono text-indigo-300">
                          {JSON.stringify(p.param_changes)}
                        </div>
                        <div className="mt-1 text-slate-200">{p.rationale}</div>
                      </div>
                    ))}
                  </div>
                ) : null}

                <div className="text-xs text-slate-300">
                  <strong>Conclusion:</strong> {cr.conclusion}
                </div>
              </div>
            );
          })}
        </div>
      ) : null}

      {loopSteps.length > 0 ? (
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5 space-y-3">
          <h2 className="text-base font-semibold text-white">
            Research Loop History (Accepted vs Rejected)
          </h2>
          <div className="space-y-2.5">
            {loopSteps.slice(0, 10).map((st) => {
              const rep = st.report as {
                summary?: Record<string, number>;
                proposal?: { param_changes?: Record<string, number>; rationale?: string };
              };
              const sum = rep.summary || {};
              return (
                <div
                  key={st.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded border border-slate-800 bg-slate-900/60 p-3 text-xs"
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[11px] uppercase ${
                          st.decision === "accepted"
                            ? "bg-emerald-500/20 text-emerald-300"
                            : st.decision === "rejected"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-slate-700 text-slate-200"
                        }`}
                      >
                        {st.decision}
                      </span>
                      <span className="font-semibold text-white">
                        Iter {st.iteration} · {st.strategy}
                      </span>
                      <span className="font-mono text-slate-400">
                        {JSON.stringify(st.params)}
                      </span>
                    </div>
                    {rep.proposal ? (
                      <div className="text-slate-300">{rep.proposal.rationale}</div>
                    ) : null}
                  </div>
                  <div className="flex gap-4 font-mono tabular-nums text-slate-200">
                    <span>OOS Sh: {formatNum(sum.oos_sharpe)}</span>
                    <span>OOS MDD: {formatPct(sum.oos_mdd)}</span>
                    <span>Trades: {sum.n_trades ?? "—"}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : null}

      {qaAndCompare.length > 0 ? (
        <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-5 space-y-3">
          <h2 className="text-base font-semibold text-white">Comparisons & Q&amp;A</h2>
          {qaAndCompare.slice(0, 5).map((item) => {
            const rep = item.report as {
              answer?: string;
              evidence?: Record<string, number>;
              narrative?: { answer?: string; evidence?: Record<string, number> };
            };
            const ans = rep.narrative?.answer || rep.answer || "";
            const evMap = rep.narrative?.evidence || rep.evidence || {};
            return (
              <div
                key={item.id}
                className="rounded border border-slate-800 bg-slate-900/60 p-3 space-y-2 text-xs"
              >
                <div className="flex justify-between text-slate-400">
                  <span className="font-mono uppercase">{item.report_type}</span>
                  <span>{formatIST(item.created_at)}</span>
                </div>
                {item.prompt_question ? (
                  <div className="font-medium text-amber-200">Q: {item.prompt_question}</div>
                ) : null}
                <div className="text-sm text-slate-100">{ans}</div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(evMap).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300"
                    >
                      {k}: {Number(v).toFixed(4)}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
