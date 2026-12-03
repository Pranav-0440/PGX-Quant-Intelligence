# PGX Quant Intelligence

AI-powered cryptocurrency perpetuals strategy backtesting platform with an adversarial Critic Agent, Trust Score overfitting analysis, and closed-loop out-of-sample verification.

> **Build Status**: **Phases 1–3 Complete** (Data loader/cache + 8h funding, event-driven perpetuals engine, 4 strategies, reference validation report, and Trust Score 0–100 robustness suite). Phases 4–7 (Critic/Judge loop, FastAPI + PostgreSQL persistence, updated 5-page UI + Gallery, and Docker Compose runtime) are staged next.

---

## Architecture (Target)

```mermaid
flowchart LR
  Data["Data Loader & Cache (Binance Public + 8h Funding)"] --> Engine["Event-Driven Perps Engine (Long/Short, 1-10x, Funding, Liq)"]
  Engine --> Metrics["Metrics & Regime Tagging"]
  Metrics --> Analysis["Analysis Module (Trust Score 0-100, WF, MC, DSR)"]
  Analysis --> Evidence["Structured JSON Evidence Pack"]
  Evidence --> Critic["Adversarial Critic + Judge Closed Loop"]
  Critic --> API["FastAPI + PostgreSQL"]
  API --> UI["Next.js Dashboard on Vercel"]
```

---

## Quickstart & Verification (Phases 1–3)

1. **Inspect or refresh offline ~2-year sample datasets (`BTCUSDT`, `ETHUSDT`, `1h` + `8h` funding)**:
   ```bash
   backend/.venv/Scripts/python scripts/fetch_sample_data.py --source synthetic
   # Or online via Binance public endpoints:
   backend/.venv/Scripts/python scripts/fetch_sample_data.py --source auto
   ```

2. **Generate independent reference validation report**:
   ```bash
   $env:PYTHONPATH="backend"; backend/.venv/Scripts/python -m app.validation.reference
   ```

3. **Run all backend tests (26 tests across Phases 1–3 + Reference Validation)**:
   ```bash
   backend/.venv/Scripts/python -m pytest backend/tests
   ```

4. **Environment variables**: see [`.env.example`](.env.example) and [`frontend/.env.example`](frontend/.env.example).

---

## Free Deployment (Vercel Frontend + Render Backend + Neon Postgres)

*(Requires Phases 4–7 completion before live backend routes go online; frontend deploys independently to Vercel.)*

1. **Frontend on Vercel**:
   - Import the repo at [vercel.com](https://vercel.com) with **Root Directory** = `frontend`.
   - Set environment variable `NEXT_PUBLIC_API_URL` to your deployed backend URL (e.g., `https://pgx-quant-backend.onrender.com`).
   - Vercel uses [`frontend/vercel.json`](frontend/vercel.json) and Next.js App Router build (`npm run build`).
2. **Backend on Render**:
   - Use [`render.yaml`](render.yaml) (Python 3.11 runtime, 1 Uvicorn worker, `/health` check) connected to a free PostgreSQL DB (e.g., Neon).
   - Set `DATABASE_URL`, `CORS_ORIGINS` (`https://<your-app>.vercel.app`), and `MOCK_LLM=1`.

---

## Repository Structure

- `backend/app/core/`: Config (`config.py`, including Render/Neon `postgres://` URL normalization and Vercel CORS regex), SQLAlchemy 2 setup (`database.py`), structured JSON logging (`logging.py`)
- `backend/app/data/`: Binance public klines/funding client, Parquet/CSV cache + SHA-256 hash, quality validator, `MarketDataLoader`
- `backend/app/engine/`: Event-driven perpetuals engine (`CausalDataFeed`, `PortfolioManager`, `ExecutionSimulator`, `CausalRegimeTracker`, `metrics.py`, `runner.py`)
- `backend/app/strategies/`: `Strategy` ABC + 4 built-in strategies (`ma_crossover`, `rsi_mean_reversion`, `donchian_breakout`, `funding_contrarian`)
- `backend/app/analysis/`: Trust Score 0–100 (`walk_forward.py`, `stability.py`, `monte_carlo.py`, `deflated_sharpe.py`, `consistency.py`, `trust_score.py`)
- `backend/app/validation/`: Independent vectorized pandas reference backtester (`reference.py`) → [`docs/validation_report.md`](docs/validation_report.md)
- `sample_data/`: Committed ~2-year `BTCUSDT` and `ETHUSDT` `1h` OHLCV + `8h` funding rate series (`Parquet` + `CSV`)
- `frontend/`: Next.js App Router + Tailwind + Lightweight Charts (`vercel.json`, `.env.example`)
