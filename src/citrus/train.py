"""Fit the release bundles on ALL labelled campaigns, version them and register them in MLflow.

Reads the frozen decision written by ``python -m citrus.backtest`` (reports/decision.json): the champion is the
stronger benchmark unless a model passed the selection rule; the other method is kept as the experimental candidate.
Training never runs inside prediction.

CLI: ``python -m citrus.train --config configs/default.yaml``
     ``python -m citrus.train --set-champion <version>``   (rollback: repoint the champion alias, no retraining)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .backtest import Workspace
from .baselines import YieldTable
from .config import DEFAULT_CONFIG, ensure_dir, git_commit, load_config, setup_logging
from .data import input_manifest
from .features import labels_table
from .models import fit_model
from .predict import Forecaster, load_forecaster, read_pointer, save_forecaster
from .validation import DataError

log = logging.getLogger("citrus.train")


def _write_pointer(models_dir: Path, ptr: dict) -> None:
    (models_dir / "registry.json").write_text(json.dumps(ptr, indent=2), encoding="utf-8")


def train_release(cfg: dict) -> dict:
    """Train B1 and the candidate model, save versioned bundles, register both in MLflow with aliases."""
    import mlflow
    from mlflow import MlflowClient

    from . import tracking

    dec_path = Path(cfg["output_dir"]) / "decision.json"
    if not dec_path.exists():
        raise DataError(f"{dec_path} not found. Run `python -m citrus.backtest` first: the model decision is made on the backtest.")
    decision = json.loads(dec_path.read_text(encoding="utf-8"))
    ws = Workspace.open(cfg)
    lab = cfg["campaigns"]["labelled"]
    dhash = input_manifest(cfg["data_dir"], cfg["cutoff"])["manifest_hash"][:10]
    if dhash != decision["dataset_hash"]:
        log.warning("input data changed since the backtest (%s -> %s): rerun the backtest", decision["dataset_hash"], dhash)
    feats = ws.features(lab, lab)
    table = YieldTable(feats)
    hist = labels_table(ws.units[ws.units.split == "train"], ws.parc_units, ws.min_area)
    tol = tuple(cfg["fallback"]["area_ratio_tolerance"])
    ch = cfg["_config_hash"]
    spec = decision["candidate_spec"]
    fm = fit_model(feats, spec["feature_set"], spec["target_mode"], spec["family"], cfg["model"]["seed"])
    bench = Forecaster(f"citrus-B1-{dhash}-{ch}", "B1", table, None, tuple(lab), tol)
    model = Forecaster(f"citrus-{cfg['model']['candidate']}-{dhash}-{ch}", "model", table, fm, tuple(lab), tol)
    champ, cand = (model, bench) if decision["champion"] not in ("B0", "B1") else (bench, model)
    champ.status, cand.status = "champion", "experimental"
    meta = {
        "decision": decision,
        "dataset_hash": dhash,
        "config_hash": ch,
        "git_commit": git_commit(),
        "cutoff": cfg["cutoff"],
        "synthetic": bool(cfg.get("synthetic", False)),
    }
    models_dir = ensure_dir(Path(cfg["models_dir"]))
    for fc in (champ, cand):
        save_forecaster(fc, models_dir / fc.version, hist, meta)

    tracking.setup(cfg["mlflow_dir"])
    client, reg = MlflowClient(), {}
    probe = feats.head(60)
    with mlflow.start_run(run_name="release-bundles"):
        mlflow.set_tags({"git_commit": git_commit(), "synthetic": str(cfg.get("synthetic", False))})
        mlflow.log_params(
            {"dataset_hash": dhash, "config_hash": ch, "training_campaigns": ",".join(lab), "cutoff": json.dumps(cfg["cutoff"])}
        )
        for role, fc in (("candidate", cand), ("champion", champ)):
            d = models_dir / fc.version
            info = mlflow.pyfunc.log_model(
                name=f"model_{role}",
                python_model=tracking.ForecasterPyfunc(),
                artifacts={"bundle": str(d)},
                code_paths=[str(Path(__file__).parent)],
                registered_model_name=tracking.MODEL_NAME,
                pip_requirements=["pandas", "numpy", "scikit-learn", "catboost", "joblib", "pyyaml"],
            )
            ver = str(info.registered_model_version)
            client.set_registered_model_alias(tracking.MODEL_NAME, role, ver)
            client.set_model_version_tag(tracking.MODEL_NAME, ver, "forecaster_version", fc.version)
            # reload check: the registered bundle must reproduce the local forecaster
            loaded = mlflow.pyfunc.load_model(f"models:/{tracking.MODEL_NAME}@{role}")
            local, _, _ = load_forecaster(d)
            same = np.allclose(loaded.predict(probe), local.predict(probe)["pred_kg"], rtol=1e-9, atol=1e-6)
            if not same:
                raise DataError(f"registry reload mismatch for {role} {fc.version}")
            reg[role] = {"mlflow_version": ver, "version": fc.version, "method": fc.method, "reload_check": "ok"}
    ptr = {"champion": champ.version, "candidate": cand.version, "mlflow": reg}
    _write_pointer(models_dir, ptr)
    (Path(cfg["output_dir"]) / "registry.json").write_text(json.dumps(ptr, indent=2), encoding="utf-8")
    log.info("champion=%s candidate=%s", champ.version, cand.version)
    return ptr


def set_champion(cfg: dict, version: str) -> dict:
    """Rollback / promotion: repoint the champion to an existing bundle and move the MLflow alias. No retraining."""
    from mlflow import MlflowClient

    from . import tracking

    models_dir = Path(cfg["models_dir"])
    if not (models_dir / version / "forecaster.joblib").exists():
        raise DataError(f"Unknown version {version}. Available: {sorted(p.name for p in models_dir.iterdir() if p.is_dir())}")
    ptr = read_pointer(models_dir)
    ptr["previous_champion"], ptr["champion"] = ptr["champion"], version
    tracking.setup(cfg["mlflow_dir"])
    client = MlflowClient()
    for mv in client.search_model_versions(f"name='{tracking.MODEL_NAME}'"):
        if mv.tags.get("forecaster_version") == version:
            client.set_registered_model_alias(tracking.MODEL_NAME, "champion", mv.version)
    _write_pointer(models_dir, ptr)
    log.info("champion is now %s (was %s)", version, ptr["previous_champion"])
    return ptr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m citrus.train", description="Train release bundles on all labelled campaigns and register them"
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set-champion", metavar="VERSION", help="rollback/promote an existing bundle without retraining")
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    try:
        ptr = set_champion(cfg, a.set_champion) if a.set_champion else train_release(cfg)
    except (FileNotFoundError, DataError) as e:
        log.error("Training failed: %s", e)
        return 1
    print(json.dumps({k: v for k, v in ptr.items() if k != "mlflow"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
