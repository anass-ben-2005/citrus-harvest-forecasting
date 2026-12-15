"""End-to-end demonstration: validate -> backtest -> train -> predict -> monitor.

``python -m citrus.run --config configs/demo.yaml`` runs on synthetic data and writes everything under
``outputs/demo/``. Each stage is also available as its own command (validate, backtest, train, predict, monitor).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from . import backtest, monitor, predict, synthetic, train, validation
from .config import ensure_dir, load_config, setup_logging

log = logging.getLogger("citrus.run")


def run_pipeline(cfg: dict, clean: bool = True) -> Path:
    """Run all stages. With a synthetic config, previous demo outputs are removed first so the run is repeatable."""
    if cfg.get("synthetic"):
        if not (Path(cfg["data_dir"]) / "train.csv").exists():
            log.info("generating synthetic data in %s", cfg["data_dir"])
            synthetic.generate(cfg["data_dir"])
        if clean:
            for k in ("output_dir", "models_dir", "mlflow_dir"):
                shutil.rmtree(cfg[k], ignore_errors=True)
    ensure_dir(Path(cfg["output_dir"]))
    log.info("=== validate ===")
    validation.run_validate(cfg)
    log.info("=== backtest ===")
    backtest.run_backtest(cfg)
    log.info("=== train ===")
    train.train_release(cfg)
    log.info("=== predict ===")
    out = predict.run_predict(cfg, overwrite=True)
    log.info("=== monitor ===")
    monitor.run_monitor(cfg, out)
    log.info(
        "done. Outputs in %s ; MLflow UI: mlflow ui --backend-store-uri sqlite:///%s/mlflow.db",
        cfg["output_dir"],
        Path(cfg["mlflow_dir"]).as_posix(),
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m citrus.run", description="Run the full pipeline (demo on synthetic data by default)")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--keep", action="store_true", help="do not wipe previous demo outputs")
    a = ap.parse_args(argv)
    setup_logging()
    run_pipeline(load_config(a.config), clean=not a.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
