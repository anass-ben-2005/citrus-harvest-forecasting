"""Batch forecast from a SAVED model bundle. Prediction never trains.

A ``Forecaster`` is the unit that is versioned: either baseline B1 (site x variety yield tables) or a fitted
CatBoost model, plus the yield tables needed for fallbacks and for the reference rule (B0).

CLI: ``python -m citrus.predict --config configs/default.yaml --output reports/forecast.csv``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .baselines import YieldTable, benchmark_b0, benchmark_b1
from .config import DEFAULT_CONFIG, ensure_dir, load_config, rel_path, setup_logging
from .data import KEY, Raw, campaign_start_year, cutoff_date, input_manifest
from .features import build_features
from .models import FittedModel, predict_units
from .validation import DataError, validate_parcel_file

log = logging.getLogger("citrus.predict")

UPLOAD_REQUIRED = ["Campagne", "Libelle Site", "Num Parcelle", "Libelle Variete", "Area_ha"]
UPLOAD_OPTIONAL = {"Region": "UNKNOWN", "Plant_year": np.nan, "Porte Greffe": "UNKNOWN"}
TEMPLATE_COLUMNS = UPLOAD_REQUIRED + list(UPLOAD_OPTIONAL)


@dataclass
class Forecaster:
    version: str  # immutable id, recorded on every forecast
    method: str  # "B1" | "model"
    table: YieldTable  # learned on the training campaigns
    model: FittedModel | None = None
    trained_on: tuple = ()
    area_ratio_tolerance: tuple = (0.8, 1.25)
    status: str = "champion"  # champion | experimental

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Return ``pred_kg`` and ``ok`` (False when a fallback replaced the intended method)."""
        if self.method == "B1" or self.model is None:
            return benchmark_b1(feats, self.table)
        r = predict_units(self.model, feats)
        bad = ~r["ok"]
        if bad.any():
            r.loc[bad, "pred_kg"] = benchmark_b1(feats, self.table).loc[bad, "pred_kg"]
        return r

    def reference(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Last year's rule (baseline B0) as the planner's comparison."""
        return benchmark_b0(feats, self.table, *self.area_ratio_tolerance)


# ---------------------------------------------------------------------------- bundles
def save_forecaster(f: Forecaster, path: str | Path, history: pd.DataFrame, extra: dict | None = None) -> None:
    """Write ``forecaster.joblib`` + ``history_snapshot.csv`` + ``metadata.json`` into a versioned folder."""
    d = ensure_dir(Path(path))
    joblib.dump(f, d / "forecaster.joblib")
    history.to_csv(d / "history_snapshot.csv", index=False)
    meta = {
        "version": f.version,
        "method": f.method,
        "status": f.status,
        "trained_on": list(f.trained_on),
        "unit": "kg per parcel per campaign",
        "expected_input_columns": TEMPLATE_COLUMNS,
        "feature_columns": f.model.feature_cols if f.model else [],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load_forecaster(path: str | Path) -> tuple[Forecaster, pd.DataFrame, dict]:
    d = Path(path)
    if not (d / "forecaster.joblib").exists():
        raise FileNotFoundError(f"No saved model in {d}. Run `python -m citrus.train` first.")
    hist = pd.read_csv(d / "history_snapshot.csv", dtype={"Num Parcelle": str})
    return joblib.load(d / "forecaster.joblib"), hist, json.loads((d / "metadata.json").read_text(encoding="utf-8"))


def read_pointer(models_dir: Path) -> dict:
    p = Path(models_dir) / "registry.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python -m citrus.train` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_bundle(cfg: dict, ref: str | None = None) -> Path:
    """``ref`` may be a folder, a version id, an alias (champion|candidate) or None (= champion)."""
    if ref and Path(ref).exists():
        return Path(ref)
    ptr = read_pointer(cfg["models_dir"])
    version = ptr.get(ref or "champion", ref)
    return Path(cfg["models_dir"]) / version


# ---------------------------------------------------------------------------- features for a parcel file
def _empty_raw() -> Raw:
    e = pd.DataFrame
    return Raw(
        e(),
        e(),
        e(),
        e(columns=["Campagne", "Num Parcelle", "Libelle Site", "Date", "Eau_m3"]),
        e(columns=["Campagne", "Num Parcelle", "Libelle Site", "Date", "N", "P", "K"]),
    )


def prepare_upload(df: pd.DataFrame, min_area: float = 0.05):
    """Validate a planner's parcel file (see ``validation.validate_parcel_file``)."""
    return validate_parcel_file(df, UPLOAD_REQUIRED, UPLOAD_OPTIONAL, min_area)


def features_from_upload(clean: pd.DataFrame, history: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Features for a parcel file. History comes from the saved snapshot (earlier campaigns only)."""
    u = clean.copy()
    u["Code Ferme"], u["CodeTracabilite"], u["split"], u["Tonnage_kg"] = "", "", "test", np.nan
    u["unit_id"] = u["Campagne"] + "|" + u["Libelle Site"] + "|" + u["Num Parcelle"]
    p = u[KEY + ["Libelle Variete", "Area_ha", "Plant_year", "Porte Greffe"]].rename(columns={"Area_ha": "Area_start"})
    p["Area_end"], p["n_parc_rows"] = p["Area_start"], 1
    return build_features(
        u.drop(columns=["Area_ha", "Plant_year", "Porte Greffe"]), _empty_raw(), history, cfg["cutoff"], p, cfg["fallback"]["min_area_ha"]
    )


# ---------------------------------------------------------------------------- forecast table
def forecast_id(version: str, unit_id: str, cutoff: str) -> str:
    """Deterministic id: the same model, unit and cutoff always give the same id (re-runs stay traceable)."""
    return hashlib.sha1(f"{version}|{unit_id}|{cutoff}".encode()).hexdigest()[:12]


def make_forecast(
    feats: pd.DataFrame, fc: Forecaster, cfg: dict, forecast_date: date | None = None, dataset_hash: str = ""
) -> pd.DataFrame:
    """Forecast every unit of ``feats`` and attach flags, review status and traceability columns."""
    p, ref = fc.predict(feats), fc.reference(feats)
    out = feats[["Campagne", "Libelle Site", "Num Parcelle", "Libelle Variete", "Area_ha", "Prod_N1", "unit_id"]].copy()
    camp = out["Campagne"].iloc[0] if len(out) else cfg["campaigns"]["forecast"]
    cutoff = cutoff_date(camp, cfg["cutoff"]).date().isoformat()
    out.insert(0, "forecast_id", [forecast_id(fc.version, u, cutoff) for u in out["unit_id"]])
    out.insert(1, "forecast_date", (forecast_date or date.today()).isoformat())
    out.insert(2, "forecast_cutoff", cutoff)
    out["predicted_kg"] = p["pred_kg"].round(0).to_numpy()
    out["predicted_t"] = (out["predicted_kg"] / cfg["units"]["display_divisor"]).round(3)
    out["reference_kg"] = ref["pred_kg"].round(0).to_numpy()
    out["model_version"], out["config_hash"], out["dataset_hash"] = fc.version, cfg["_config_hash"], dataset_hash
    ratio = cfg["review"]["large_change_ratio"]
    reasons = []
    for (_, r), ok in zip(out.iterrows(), p["ok"]):
        why = []
        if not ok or pd.isna(r["Area_ha"]) or r["Area_ha"] <= 0:
            why.append("area missing/invalid: fallback group median used")
        if (r["Libelle Site"], r["Libelle Variete"]) not in fc.table.by_sv:
            why.append("site/variety not seen in training: broader yield used")
        if pd.isna(r["Prod_N1"]):
            why.append("no previous-campaign history")
        elif r["Prod_N1"] > 0 and abs(r["predicted_kg"] / r["Prod_N1"] - 1) > ratio:
            why.append(f"forecast differs >{int(ratio * 100)}% from last campaign")
        reasons.append("; ".join(why))
    out["review_reason"] = reasons
    out["review_status"] = np.where(out["review_reason"] == "", "ok", "needs_review")
    bad_area = out["review_reason"].str.contains("area missing")
    out["data_quality_status"] = np.where(bad_area, "incomplete_area", "complete")
    out["site_total_complete"] = ~out["Libelle Site"].isin(set(out.loc[bad_area, "Libelle Site"]))
    out["planner_adjustment_kg"], out["planner_adjustment_reason"] = np.nan, ""
    return out.drop(columns=["Prod_N1"])


def site_summary(fc_df: pd.DataFrame, capacity_t: dict | None = None) -> pd.DataFrame:
    """Tonnes per site, difference with the reference rule, incomplete-total warning and optional capacity gap."""
    g = (
        fc_df.groupby("Libelle Site")
        .agg(
            forecast_t=("predicted_kg", lambda s: s.sum() / 1000),
            reference_t=("reference_kg", lambda s: s.sum() / 1000),
            units=("unit_id", "size"),
            to_review=("review_status", lambda s: (s != "ok").sum()),
            complete=("site_total_complete", "all"),
        )
        .reset_index()
    )
    g["difference_t"] = g["forecast_t"] - g["reference_t"]
    g["total_status"] = np.where(g["complete"], "complete", "INCOMPLETE: area missing for at least one parcel")
    if capacity_t is not None:
        g["booked_capacity_t"] = g["Libelle Site"].map(capacity_t)
        g["gap_t"] = g["forecast_t"] - g["booked_capacity_t"]  # positive = capacity short
    return g


def run_predict(
    cfg: dict,
    output: str | Path | None = None,
    campaign: str | None = None,
    bundle: str | None = None,
    parcels: str | Path | None = None,
    overwrite: bool = False,
    forecast_date: date | None = None,
) -> Path:
    """Generate and write the forecast, its site summary, metadata and a line in the forecast log."""
    from .backtest import Workspace

    campaign = campaign or cfg["campaigns"]["forecast"]
    out_dir = ensure_dir(cfg["output_dir"])
    output = Path(output) if output else out_dir / f"forecast_{campaign.replace('/', '-')}.csv"
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Forecasts are never overwritten silently: use --overwrite or another --output.")
    fc, hist, meta = load_forecaster(resolve_bundle(cfg, bundle))
    if campaign in fc.trained_on:
        raise DataError(
            f"Model {fc.version} was trained on campaign {campaign}, so forecasting it would be in-sample. "
            "Use `python -m citrus.backtest` for historical evaluation."
        )
    hist = hist[hist["Campagne"].map(campaign_start_year) < campaign_start_year(campaign)]
    if parcels:
        clean, issues = prepare_upload(pd.read_csv(parcels, dtype={"Num Parcelle": str}), cfg["fallback"]["min_area_ha"])
        if len(issues):
            log.warning("%d parcel(s) with missing/invalid area: their site totals will be INCOMPLETE", len(issues))
        feats = features_from_upload(clean, hist, cfg)
        dhash = "file:" + hashlib.sha256(Path(parcels).read_bytes()).hexdigest()[:10]
    else:
        ws = Workspace.open(cfg)
        known = [c for c in cfg["campaigns"]["labelled"] if campaign_start_year(c) < campaign_start_year(campaign)]
        if campaign not in set(ws.units[ws.units.split == "test"].Campagne):
            raise DataError(f"Campaign {campaign} has no units to forecast in test.csv.")
        feats = ws.features([campaign], known)
        dhash = input_manifest(cfg["data_dir"], cfg["cutoff"])["manifest_hash"][:10]
    fdf = make_forecast(feats, fc, cfg, forecast_date, dhash)
    ensure_dir(output.parent)
    fdf.to_csv(output, index=False)
    summ = site_summary(fdf)
    summ.to_csv(output.with_name(output.stem + "_summary.csv"), index=False)
    info = {
        "forecast_file": rel_path(output),
        "campaign": campaign,
        "model_version": fc.version,
        "model_status": fc.status,
        "forecast_cutoff": fdf["forecast_cutoff"].iloc[0],
        "forecast_date": fdf["forecast_date"].iloc[0],
        "config_hash": cfg["_config_hash"],
        "dataset_hash": dhash,
        "units": int(len(fdf)),
        "total_t": round(float(fdf["predicted_kg"].sum() / 1000), 1),
        "units_needing_review": int((fdf["review_status"] != "ok").sum()),
        "incomplete_sites": summ.loc[~summ["complete"], "Libelle Site"].tolist(),
        "synthetic": bool(cfg.get("synthetic", False)),
        "scored": False,
        "note": "Unscored forecast: no accuracy is claimed until actual production is available.",
    }
    output.with_name(output.stem + "_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log_file = out_dir / "forecast_log.csv"
    pd.DataFrame(
        [
            {
                k: info[k]
                for k in ("forecast_date", "campaign", "model_version", "config_hash", "dataset_hash", "units", "total_t", "forecast_file")
            }
        ]
    ).to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
    if info["incomplete_sites"]:
        log.warning("INCOMPLETE site totals (do not book on them): %s", ", ".join(info["incomplete_sites"]))
    log.info("%d units, %.0f t, model %s -> %s", info["units"], info["total_t"], fc.version, output)
    return output


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m citrus.predict", description="Generate a batch forecast from a saved model (never retrains)"
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--output", help="forecast CSV (default: <output_dir>/forecast_<campaign>.csv)")
    ap.add_argument("--campaign", help="campaign to forecast (default: config campaigns.forecast)")
    ap.add_argument("--model", help="alias (champion|candidate), version id or bundle folder (default: champion)")
    ap.add_argument("--parcels", help="optional planner parcel CSV instead of the packaged test units")
    ap.add_argument("--forecast-date", help="ISO date recorded on the forecast (default: today)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing forecast file")
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    try:
        run_predict(
            cfg, a.output, a.campaign, a.model, a.parcels, a.overwrite, date.fromisoformat(a.forecast_date) if a.forecast_date else None
        )
    except (FileNotFoundError, FileExistsError, DataError) as e:
        log.error("Prediction failed: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
