# PGX Quant Intelligence

AI-powered cryptocurrency perpetuals strategy backtesting platform with an adversarial Critic Agent, Trust Score overfitting analysis, and closed-loop out-of-sample verification.

> **Build Status**: **Phase 1 Complete** (Project scaffold, config/logging/database core, Binance public klines + 8h funding loader/cache, and offline ~2-year `sample_data/`). Phases 2–7 (event-driven perps engine, Trust Score module, Critic/Judge loop, FastAPI API, 5-page frontend, and full Docker Compose runtime) are staged next.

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
  API --> UI["Next.js Dashboard (5 Pages)"]
```

---

## Phase 1 Quickstart & Verification

1. **Inspect or refresh offline ~2-year sample datasets (`BTCUSDT`, `ETHUSDT`, `1h` + `8h` funding)**:
   ```bash
   backend/.venv/Scripts/python scripts/fetch_sample_data.py --source synthetic
   # Or online via Binance public endpoints:
   backend/.venv/Scripts/python scripts/fetch_sample_data.py --source auto
   ```

2. **Run Phase 1 unit tests**:
   ```bash
   backend/.venv/Scripts/python -m pytest backend/tests/test_phase1_data.py
   ```

3. **Environment variables**: see [`.env.example`](.env.example).

---

## Repository Structure

- `backend/app/core/`: Config (`config.py`), SQLAlchemy 2 setup (`database.py`), structured JSON logging (`logging.py`)
- `backend/app/data/`: Binance public klines/funding client (`binance_client.py`), Parquet/CSV cache + SHA-256 hash (`cache.py`), quality validator (`validator.py`), `MarketDataLoader` (`loader.py`)
- `backend/alembic/`: Alembic migration environment
- `sample_data/`: Committed ~2-year `BTCUSDT` and `ETHUSDT` `1h` OHLCV + `8h` funding rate series (`Parquet` + `CSV`)
- `scripts/fetch_sample_data.py`: CLI to populate or refresh sample datasets
- `frontend/`: Next.js TypeScript + Tailwind workspace (to be connected to new endpoints in Phase 6)

---

## Limitations (Current Phase & Design Scope)

- Historical funding rates in `sample_data/` are deterministic offline series when generated with `--source synthetic`; live Binance public klines/funding require outbound network via `--source auto`.
- Order-book depth / partial fills are not simulated; slippage uses base bps plus volatility scaling (Phase 2).
- `docker compose up` full-stack startup depends on Phases 5–7 (`app/main.py` and `frontend/Dockerfile`).
