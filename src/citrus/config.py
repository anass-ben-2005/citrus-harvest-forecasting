"""Configuration: YAML file + environment overrides, resolved paths and a config hash.

All paths in the YAML are relative to the project root (override with ``CITRUS_HOME``) unless absolute.
``CITRUS_DATA_DIR`` overrides ``data_dir`` so private data never has to live inside the repository.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("CITRUS_HOME", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
log = logging.getLogger("citrus")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path | None = None) -> dict:
    """Load a YAML config, resolve its paths and attach ``_config_hash`` and ``_root``."""
    path = _resolve(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    for key in ("data_dir", "output_dir", "models_dir", "mlflow_dir"):
        cfg[key] = _resolve(os.environ.get("CITRUS_DATA_DIR", cfg[key]) if key == "data_dir" else cfg[key])
    if cfg.get("actuals_file"):
        cfg["actuals_file"] = _resolve(cfg["actuals_file"])
    cfg["_root"] = ROOT
    cfg["_config_path"] = path
    cfg["_config_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return cfg


def replay_plan(cfg: dict) -> list[tuple[list[str], str, str]]:
    """Chronological replays ``(train_campaigns, evaluated_campaign, role)``.

    Every labelled campaign after the first is evaluated once, training on all earlier ones.
    The last labelled campaign is the retrospective *audit* (it was used during notebook development,
    so it is not a clean hold-out); the others are *development* campaigns.
    """
    lab = cfg["campaigns"]["labelled"]
    return [(lab[:i], lab[i], "audit" if i == len(lab) - 1 else "development") for i in range(1, len(lab))]


def git_commit() -> str:
    """Current git commit if the project is a git repository, else a clear marker."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "no-commit"
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def rel_path(p: str | Path) -> str:
    """Project-relative path (forward slashes) so metadata never leaks a user's absolute directory."""
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.name
