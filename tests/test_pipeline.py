"""End-to-end run on SYNTHETIC data: validate -> backtest -> train -> predict -> monitor, plus lifecycle checks."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citrus import monitor, predict, synthetic, train
from citrus.config import load_config, replay_plan
from citrus.run import run_pipeline
from citrus.validation import DataError


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    c = load_config("configs/demo.yaml")
    synthetic.generate(root / "data", n_sites=4, parcels_per_site=6)
    c.update(
        data_dir=root / "data",
        output_dir=root / "reports",
        models_dir=root / "models",
        mlflow_dir=root / "mlruns",
        actuals_file=root / "data" / "actuals_24-25.csv",
    )
    run_pipeline(c)
    return c


def test_expected_outputs_exist(cfg):
    for f in [
        "data_quality_report.json",
        "model_comparison.csv",
        "evaluation_metrics.json",
        "decision.json",
        "error_analysis.md",
        "forecast_24-25.csv",
        "forecast_24-25_summary.csv",
        "forecast_24-25_metadata.json",
        "monitoring_report.md",
        "forecast_log.csv",
    ]:
        assert (cfg["output_dir"] / f).exists(), f
    assert (cfg["mlflow_dir"] / "mlflow.db").exists()


def test_replay_plan_is_chronological_and_marks_audit(cfg):
    plan = replay_plan(cfg)
    assert [(t, v, r) for t, v, r in plan][-1] == (["20/21", "21/22", "22/23"], "23/24", "audit")
    assert all(max(t) < v for t, v, _ in plan)


def test_decision_is_made_on_development_campaigns_only(cfg):
    d = json.loads((cfg["output_dir"] / "decision.json").read_text())
    assert d["audit_campaigns"] == ["23/24"] and "23/24" not in d["development_campaigns"]
    assert "not an untouched test set" in d["note"]


def test_forecast_traceability_columns(cfg):
    f = pd.read_csv(cfg["output_dir"] / "forecast_24-25.csv")
    ptr = json.loads((cfg["models_dir"] / "registry.json").read_text())
    for c in [
        "forecast_id",
        "forecast_cutoff",
        "model_version",
        "config_hash",
        "dataset_hash",
        "predicted_kg",
        "predicted_t",
        "data_quality_status",
        "review_status",
    ]:
        assert c in f.columns
    assert (f["model_version"] == ptr["champion"]).all() and f["forecast_id"].is_unique
    assert f["forecast_cutoff"].iloc[0] == "2024-12-01"
    np.testing.assert_allclose(f["predicted_t"], f["predicted_kg"] / 1000, atol=1e-3)
    meta = json.loads((cfg["output_dir"] / "forecast_24-25_metadata.json").read_text())
    assert meta["scored"] is False and meta["synthetic"] is True


def test_incomplete_site_is_never_reported_as_complete(cfg):
    f = pd.read_csv(cfg["output_dir"] / "forecast_24-25.csv")
    s = pd.read_csv(cfg["output_dir"] / "forecast_24-25_summary.csv")
    bad = set(f.loc[f.data_quality_status == "incomplete_area", "Libelle Site"])
    assert set(s.loc[~s.complete, "Libelle Site"]) == bad


def test_prediction_is_reproducible_and_never_overwrites_silently(cfg, tmp_path):
    out = cfg["output_dir"] / "forecast_24-25.csv"
    with pytest.raises(FileExistsError):
        predict.run_predict(cfg, out)
    mtimes = {p: p.stat().st_mtime for p in (cfg["models_dir"]).rglob("*.joblib")}
    again = predict.run_predict(cfg, tmp_path / "again.csv", forecast_date=date(2030, 1, 1))
    assert {p: p.stat().st_mtime for p in cfg["models_dir"].rglob("*.joblib")} == mtimes  # prediction did not retrain
    a, b = pd.read_csv(out), pd.read_csv(again)
    assert list(a.forecast_id) == list(b.forecast_id)  # deterministic ids
    np.testing.assert_allclose(a.predicted_kg, b.predicted_kg)


def test_prediction_for_a_trained_campaign_is_refused(cfg, tmp_path):
    with pytest.raises(DataError, match="in-sample"):
        predict.run_predict(cfg, tmp_path / "x.csv", campaign="23/24")


def test_registry_reload_matches_saved_bundle(cfg):
    import mlflow

    from citrus import tracking

    tracking.setup(cfg["mlflow_dir"])
    ptr = json.loads((cfg["models_dir"] / "registry.json").read_text())
    fc, _, _ = predict.load_forecaster(cfg["models_dir"] / ptr["champion"])
    loaded = mlflow.pyfunc.load_model(f"models:/{tracking.MODEL_NAME}@champion")
    from citrus.backtest import Workspace

    ws = Workspace.open(cfg)
    x = ws.features(["23/24"], ["20/21", "21/22", "22/23"]).head(30)
    np.testing.assert_allclose(loaded.predict(x), fc.predict(x)["pred_kg"], rtol=1e-9)


def test_rollback_repoints_champion_without_retraining(cfg):
    ptr = json.loads((cfg["models_dir"] / "registry.json").read_text())
    new = train.set_champion(cfg, ptr["candidate"])
    assert new["champion"] == ptr["candidate"] and new["previous_champion"] == ptr["champion"]
    train.set_champion(cfg, ptr["champion"])  # restore
    with pytest.raises(DataError, match="Unknown version"):
        train.set_champion(cfg, "nope")


def test_monitoring_evaluates_when_actuals_exist_and_degrades_gracefully_without(cfg):
    res = json.loads((cfg["output_dir"] / "monitoring.json").read_text())
    assert res["evaluation"]["site_mae_t"] > 0 and res["evaluation"]["unit_coverage_of_forecast"] > 0.9
    cfg2 = dict(cfg, actuals_file=None)
    res2 = monitor.run_monitor(cfg2, cfg["output_dir"] / "forecast_24-25.csv")
    assert res2["evaluation"] == "unavailable"
    assert "UNSCORED" in (cfg["output_dir"] / "monitoring_report.md").read_text()
    with pytest.raises(FileNotFoundError):
        monitor.run_monitor(cfg, cfg["output_dir"] / "missing.csv")
