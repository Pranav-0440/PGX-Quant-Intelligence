"use client";

import { useEffect, useRef, useState } from "react";
import { createChart, ColorType, UTCTimestamp } from "lightweight-charts";

interface Point {
  ts: string;
  equity: number;
  drawdown?: number;
}

export function EquityChart({
  points,
  title = "Equity Curve",
  showDrawdownToggle = true,
}: {
  points: Point[];
  title?: string;
  showDrawdownToggle?: boolean;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [mode, setMode] = useState<"equity" | "drawdown">("equity");

  useEffect(() => {
    const el = containerRef.current;
    if (!el || points.length === 0) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0f1520" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "#1e293b" },
        horzLines: { color: "#1e293b" },
      },
      width: el.clientWidth,
      height: 320,
      rightPriceScale: { borderColor: "#334155" },
      timeScale: { borderColor: "#334155", timeVisible: true },
    });

    // Deduplicate and sort strictly ascending by UTC seconds
    const dedup = new Map<number, { equity: number; drawdown: number }>();
    for (const p of points) {
      const sec = Math.floor(new Date(p.ts).getTime() / 1000);
      if (Number.isFinite(sec)) {
        dedup.set(sec, { equity: p.equity, drawdown: (p.drawdown ?? 0) * -100 });
      }
    }
    const sortedTimes = Array.from(dedup.keys()).sort((a, b) => a - b);

    if (mode === "equity") {
      const series = chart.addAreaSeries({
        lineColor: "#10b981",
        topColor: "rgba(16, 185, 129, 0.28)",
        bottomColor: "rgba(16, 185, 129, 0.02)",
        lineWidth: 2,
      });
      series.setData(
        sortedTimes.map((t) => ({
          time: t as UTCTimestamp,
          value: dedup.get(t)!.equity,
        }))
      );
    } else {
      const series = chart.addAreaSeries({
        lineColor: "#f43f5e",
        topColor: "rgba(244, 63, 94, 0.04)",
        bottomColor: "rgba(244, 63, 94, 0.30)",
        lineWidth: 2,
      });
      series.setData(
        sortedTimes.map((t) => ({
          time: t as UTCTimestamp,
          value: dedup.get(t)!.drawdown,
        }))
      );
    }

    chart.timeScale().fitContent();

    const ro = new ResizeObserver(() => {
      if (el) {
        chart.applyOptions({ width: el.clientWidth });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [points, mode]);

  return (
    <div className="rounded-lg border border-slate-800 bg-[#0f1520] p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
        {showDrawdownToggle && points.some((p) => p.drawdown !== undefined) ? (
          <div className="flex gap-1 rounded bg-slate-900 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setMode("equity")}
              className={`rounded px-2.5 py-1 ${
                mode === "equity"
                  ? "bg-emerald-600/20 text-emerald-400"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Equity ($)
            </button>
            <button
              type="button"
              onClick={() => setMode("drawdown")}
              className={`rounded px-2.5 py-1 ${
                mode === "drawdown"
                  ? "bg-rose-600/20 text-rose-400"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Drawdown (%)
            </button>
          </div>
        ) : null}
      </div>
      {points.length === 0 ? (
        <div className="flex h-[320px] items-center justify-center text-sm text-slate-500">
          No equity points available.
        </div>
      ) : (
        <div ref={containerRef} className="w-full" />
      )}
    </div>
  );
}
