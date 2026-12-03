/** Typed API client wrapper for PGX Quant Intelligence FastAPI backend. */

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.trim().replace(/\/$/, "") || "";

export function getApiBaseUrl(): string {
  return API_BASE || "(same-origin /api rewrite)";
}

export interface HealthInfo {
  status: string;
  database: string;
  mock_llm: boolean;
  engine_version: string;
}

export interface DatasetInfo {
  symbol: string;
  timeframe: string;
  tier: string;
  path: string;
  rows: number;
  start_ts: string | null;
  end_ts: string | null;
  dataset_hash: string;
  validation: {
    rows: number;
    duplicates: number;
    missing: number;
    invalid_ohlc: number;
    outliers: number;
    ok: boolean;
  };
}

export interface StrategyParamSpec {
  min: number;
  max: number;
  type: string;
  default: number;
}

export interface StrategyInfo {
  name: string;
  version: string;
  defaults: Record<string, number>;
  params: Record<string, StrategyParamSpec>;
}

export interface BacktestRequestPayload {
  strategy: string;
  params: Record<string, number>;
  symbol: string;
  timeframe: string;
  start: string;
  end: string;
  initial_capital: number;
  fee_rate: number;
  slippage: number;
  risk_per_trade: number;
  stop_loss: number;
  take_profit: number;
  max_exposure: number;
}

export interface TradeItem {
  id: number;
  entry_ts: string;
  exit_ts: string;
  entry: number;
  exit: number;
  qty: number;
  fees: number;
  pnl: number;
  reason: string;
  r_multiple: number;
  regime_trend: string | null;
  regime_vol: string | null;
}

export interface EquityPointItem {
  ts: string;
  equity: number;
  drawdown: number;
}

export interface MonteCarloSummary {
  n_sims: number;
  block: number;
  seed: number;
  n_trades: number;
  final_p05: number;
  final_p50: number;
  final_p95: number;
  final_mean: number;
  mdd_p05: number;
  mdd_p50: number;
  mdd_p95: number;
  mdd_mean: number;
  prob_loss: number;
  final_histogram: Array<{ bin_start: number; bin_end: number; count: number }>;
  mdd_histogram: Array<{ bin_start: number; bin_end: number; count: number }>;
  disclaimer: string;
}

export interface BacktestMetrics {
  net_pnl: number;
  return_pct: number;
  win_rate: number;
  profit_factor: number | null;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  expectancy: number;
  avg_r: number;
  n_trades: number;
  total_fees: number;
  exposure: number;
  extras?: {
    validation?: DatasetInfo["validation"];
    regime_stats?: Record<
      string,
      {
        n_trades: number;
        win_rate: number;
        expectancy: number;
        profit_factor: number | null;
        net_pnl: number;
      }
    >;
    monte_carlo?: MonteCarloSummary;
    stress?: {
      cost_x1?: Record<string, number>;
      cost_x2?: Record<string, number>;
      cost_x3?: Record<string, number>;
      neighbor_sharpes?: number[];
      shifted?: number[];
    };
    edge_significance?: {
      mean: number;
      ci95: [number, number];
      p_value_gt_zero: number;
      significant: boolean;
    };
    evidence?: Record<string, number>;
  };
}

export interface BacktestSummary {
  id: number;
  status: string;
  error_message: string | null;
  strategy: string;
  strategy_version: string;
  params: Record<string, number>;
  symbol: string;
  timeframe: string;
  start: string;
  end: string;
  dataset_hash: string | null;
  config_hash: string;
  engine_version: string;
  initial_capital: number;
  fee_rate: number;
  slippage: number;
  risk_per_trade: number;
  stop_loss: number;
  take_profit: number;
  max_exposure: number;
  created_at: string;
  metrics: BacktestMetrics | null;
}

export interface BacktestDetail extends BacktestSummary {
  trades: TradeItem[];
  equity_curve: EquityPointItem[];
}

export interface WalkForwardFold {
  fold: number;
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  params: Record<string, number>;
  train: Record<string, number | null>;
  test: Record<string, number | null>;
}

export interface SensitivityHeatmap {
  x_param: string;
  x_values: number[];
  y_param: string;
  y_values: number[];
  cells: Array<{
    x: number;
    y: number;
    sharpe: number | null;
    return_pct: number | null;
    max_drawdown: number | null;
    n_trades: number;
    valid: boolean;
  }>;
}

export interface OptimizationOut {
  id: number;
  status: string;
  error_message: string | null;
  strategy: string;
  symbol: string;
  timeframe: string;
  start: string;
  end: string;
  param_grid: Record<string, number[]>;
  train_bars: number;
  test_bars: number;
  purge_bars: number;
  trials_count: number;
  efficiency_ratio: number | null;
  fold_consistency: number | null;
  param_stability: number | null;
  oos_sharpe: number | null;
  is_sharpe: number | null;
  oos_mdd: number | null;
  folds: WalkForwardFold[] | null;
  oos_equity: Array<{ ts: string; equity: number }> | null;
  heatmap: SensitivityHeatmap | null;
  verdict: {
    label: "CANDIDATE" | "INCONCLUSIVE" | "REJECT";
    passed: number;
    total: number;
    trials: number;
    checks: Record<string, boolean>;
    chosen_params?: Record<string, number>;
    holdout_metrics?: Record<string, number>;
    edge_significance?: {
      mean: number;
      ci95: [number, number];
      significant: boolean;
    };
    stress_cost_x2?: Record<string, number>;
  } | null;
  created_at: string;
}

export interface AIReportOut {
  id: number;
  run_id: number | null;
  report_type: string;
  iteration: number | null;
  decision: string | null;
  strategy: string | null;
  params: Record<string, number> | null;
  evidence: Record<string, number>;
  report: Record<string, unknown>;
  prompt_question: string | null;
  created_at: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthInfo>("/api/health"),
  datasets: () => request<DatasetInfo[]>("/api/v1/market-data/datasets"),
  strategies: () => request<StrategyInfo[]>("/api/v1/strategies"),
  listBacktests: () => request<BacktestSummary[]>("/api/v1/backtests"),
  startBacktest: (payload: BacktestRequestPayload) =>
    request<{ id: number; status: string }>("/api/v1/backtests", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getBacktest: (id: number) => request<BacktestDetail>(`/api/v1/backtests/${id}`),
  listOptimizations: () => request<OptimizationOut[]>("/api/v1/optimization"),
  runWalkForward: (payload: {
    strategy: string;
    symbol: string;
    timeframe: string;
    start: string;
    end: string;
    param_grid: Record<string, number[]>;
    train_bars: number;
    test_bars: number;
    purge_bars: number;
    min_trades: number;
  }) =>
    request<OptimizationOut>("/api/v1/optimization/walk-forward", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runCritic: (runId: number) =>
    request<AIReportOut>(`/api/v1/ai/critic/${runId}`, { method: "POST" }),
  runResearchLoop: (payload: {
    strategy: string;
    params: Record<string, number>;
    symbol: string;
    timeframe: string;
    start: string;
    end: string;
    max_iter: number;
  }) =>
    request<AIReportOut[]>("/api/v1/ai/research-loop", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareRuns: (runIdA: number, runIdB: number) =>
    request<AIReportOut>("/api/v1/ai/compare", {
      method: "POST",
      body: JSON.stringify({ run_id_a: runIdA, run_id_b: runIdB }),
    }),
  askRun: (runId: number, question: string) =>
    request<AIReportOut>("/api/v1/ai/ask", {
      method: "POST",
      body: JSON.stringify({ run_id: runId, question }),
    }),
  listAIReports: () => request<AIReportOut[]>("/api/v1/ai/reports"),
};
