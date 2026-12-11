"""Phase 5 API, ORM persistence, and Alembic schema migration tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.core.config import get_settings
from app.core.database import get_engine
from app.main import create_app


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "phase5_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("MOCK_LLM", "1")
    get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        yield client
    get_engine().dispose()
    get_settings.cache_clear()


def _find_alembic_exe() -> str:
    cand = Path(sys.executable).parent / ("alembic.exe" if sys.platform == "win32" else "alembic")
    if cand.exists():
        return str(cand)
    found = shutil.which("alembic")
    if found:
        return found
    raise FileNotFoundError("alembic CLI executable not found in virtualenv or PATH")


def test_alembic_upgrade_and_downgrade_head(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_mig.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    backend_dir = Path(__file__).resolve().parents[1]
    env = {**os.environ, "DATABASE_URL": db_url, "MOCK_LLM": "1"}
    alembic_exe = _find_alembic_exe()

    up1 = subprocess.run(
        [alembic_exe, "upgrade", "head"],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert up1.returncode == 0
    eng = get_engine(db_url)
    tables = set(inspect(eng).get_table_names())
    assert {
        "backtest_runs",
        "trades",
        "equity_points",
        "robustness_reports",
        "critic_reports",
    }.issubset(tables)

    down = subprocess.run(
        [alembic_exe, "downgrade", "base"],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert down.returncode == 0
    tables_after_down = set(inspect(eng).get_table_names())
    assert "backtest_runs" not in tables_after_down

    subprocess.run(
        [alembic_exe, "upgrade", "head"],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    tables_reup = set(inspect(eng).get_table_names())
    assert "critic_reports" in tables_reup
    eng.dispose()


def test_system_strategies_and_market_data_endpoints(api_client: TestClient) -> None:
    for route in ("/health", "/api/health"):
        res = api_client.get(route)
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["database_connected"] is True
        assert body["mock_llm"] is True

    strat_res = api_client.get("/api/v1/strategies")
    assert strat_res.status_code == 200
    names = {s["name"] for s in strat_res.json()}
    assert {
        "ma_crossover",
        "rsi_mean_reversion",
        "donchian_breakout",
        "funding_contrarian",
    }.issubset(names)

    ds_res = api_client.get("/api/v1/market-data/datasets")
    assert ds_res.status_code == 200
    symbols = {d["symbol"] for d in ds_res.json()}
    assert {"BTCUSDT", "ETHUSDT"}.issubset(symbols)

    load_res = api_client.post(
        "/api/v1/market-data/load",
        json={"symbol": "BTCUSDT", "timeframe": "1h", "start": "2025-03-01", "end": "2025-05-01"},
    )
    assert load_res.status_code == 200
    assert load_res.json()["rows"] > 1000
    assert load_res.json()["validation"]["ok"] is True


def test_backtests_robustness_critic_closed_loop_and_delete(api_client: TestClient) -> None:
    create_res = api_client.post(
        "/api/v1/backtests?downsample=120",
        json={
            "symbol": "ETHUSDT",
            "timeframe": "1h",
            "start_date": "2025-03-06",
            "end_date": "2025-11-10",
            "strategy_name": "donchian_breakout",
            "params": {"entry_window": 36, "exit_window": 18, "allow_short": False},
            "combos_tried": 4,
            "include_robustness": True,
            "include_heatmap": True,
            "n_mc_sims": 1000,
        },
    )
    assert create_res.status_code == 201
    detail = create_res.json()
    run_id = detail["id"]
    assert detail["trade_count"] > 30
    assert len(detail["trades"]) == detail["trade_count"]
    assert len(detail["equity_curve"]) <= 120
    assert detail["robustness"] is not None
    assert detail["robustness"]["trust_score"] > 50.0
    assert detail["robustness"]["heatmap"] is not None

    list_res = api_client.get("/api/v1/backtests")
    assert list_res.status_code == 200
    items = list_res.json()
    assert len(items) == 1
    assert items[0]["id"] == run_id
    assert items[0]["latest_trust_score"] == detail["robustness"]["trust_score"]

    # Retrieve downsampled detail + explicit robustness endpoints
    det_res = api_client.get(f"/api/v1/backtests/{run_id}?downsample=80")
    assert det_res.status_code == 200
    assert len(det_res.json()["equity_curve"]) <= 80

    rob_get = api_client.get(f"/api/v1/backtests/{run_id}/robustness")
    assert rob_get.status_code == 200
    assert rob_get.json()["run_id"] == run_id

    # Run Critic in debate mode
    crit_res = api_client.post(
        "/api/v1/critic/analyze",
        json={"run_id": run_id, "mode": "debate", "include_closed_loop": False},
    )
    assert crit_res.status_code == 200
    crit = crit_res.json()
    assert crit["mode"] == "debate"
    assert crit["verdict"] == "robust"
    assert crit["verification_rate"] == 1.0
    assert crit["verified_claims"] == crit["total_claims"] > 0
    assert len(crit["debate"]) == 2

    # Run Closed Loop on same run
    cl_res = api_client.post(
        "/api/v1/critic/closed-loop",
        json={"run_id": run_id, "mode": "single"},
    )
    assert cl_res.status_code == 200
    cl = cl_res.json()
    assert len(cl["closed_loop"]) >= 1

    # List & get reports (both canonical and /api/v1/ai/reports alias)
    reps = api_client.get("/api/v1/critic/reports").json()
    alias_reps = api_client.get("/api/v1/ai/reports").json()
    assert len(reps) == 2
    assert len(alias_reps) == 2

    one_rep = api_client.get(f"/api/v1/critic/reports/{crit['id']}")
    assert one_rep.status_code == 200
    assert one_rep.json()["id"] == crit["id"]

    # Verify backtest summary reflects latest Critic verdict & verified claim badge counts
    refreshed = api_client.get("/api/v1/backtests").json()[0]
    assert refreshed["latest_verdict"] == "robust"
    assert refreshed["latest_verified_claims"] == cl["verified_claims"]

    # Delete run and confirm cascade
    del_res = api_client.delete(f"/api/v1/backtests/{run_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert api_client.get(f"/api/v1/backtests/{run_id}").status_code == 404
    assert api_client.get("/api/v1/critic/reports").json() == []


def test_gallery_and_evaluation_report_endpoints(api_client: TestClient) -> None:
    list_res = api_client.get("/api/v1/gallery")
    assert list_res.status_code == 200
    cases = list_res.json()
    assert len(cases) == 8
    assert any(c["case_id"] == "overfit_btc_don_headline" and c["headline"] for c in cases)

    det_res = api_client.get("/api/v1/gallery/overfit_btc_don_headline")
    assert det_res.status_code == 200
    assert det_res.json()["latest_run_id"] is None

    assert api_client.get("/api/v1/gallery/nonexistent_case").status_code == 404

    run_res = api_client.post(
        "/api/v1/gallery/overfit_btc_don_headline/run",
        json={"mode": "single", "include_closed_loop": False, "include_heatmap": False},
    )
    assert run_res.status_code == 200
    out = run_res.json()
    assert out["trust_score"] < 50.0
    assert out["critic"]["verdict"] == "likely_overfit"
    assert out["critic"]["verification_rate"] == 1.0

    # Confirm gallery listing reflects newly persisted run metadata
    after_det = api_client.get("/api/v1/gallery/overfit_btc_don_headline").json()
    assert after_det["latest_run_id"] == out["run_id"]
    assert after_det["latest_verdict"] == "likely_overfit"
    assert after_det["latest_verified_claims"] == out["critic"]["verified_claims"]

    eval_res = api_client.get("/api/v1/evaluation/report")
    assert eval_res.status_code == 200
    assert eval_res.json()["exists"] is True
    assert "PGX Quant Intelligence" in eval_res.json()["markdown"]


def test_backtest_validation_error_returns_400(api_client: TestClient) -> None:
    res = api_client.post(
        "/api/v1/backtests",
        json={
            "symbol": "BTCUSDT",
            "timeframe": "1h",
            "strategy_name": "donchian_breakout",
            "params": {"entry_window": 20, "exit_window": 40},  # invalid exit >= entry
            "include_robustness": False,
        },
    )
    assert res.status_code == 400
    assert "entry_window" in res.json()["detail"] or "exit" in res.json()["detail"]
