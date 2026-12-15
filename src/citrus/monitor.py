"""Lightweight monitoring of a forecast: input checks, feature-missing rates, distribution, comparison with
previous production and, when actuals exist, actual-versus-predicted evaluation.

CLI: ``python -m citrus.monitor --config configs/default.yaml --forecast reports/forecast_24-25.csv [--actuals file.csv]``
Missing actuals are normal (the campaign is not harvested yet): the report says so and exits successfully.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import DEFAULT_CONFIG, ensure_dir, load_config, rel_path, setup_logging
from .data import KEY, input_files
from .evaluate import md_table, site_table, summarise
from .validation import DataError

log = logging.getLogger("citrus.monitor")


def pre_forecast_checks(data_dir: str | Path, units: pd.DataFrame, min_area: float = 0.05) -> pd.DataFrame:
    """Duplicate keys, missing files, invalid areas. Returns a correction report (empty = pass)."""
    rows = []
    d = Path(data_dir)
    for f in input_files(d):
        if not (d / f).exists():
            rows.append({"check": "missing file", "detail": f, "action": "block affected totals"})
    if len(list(d.glob("Irrigation_*.csv"))) == 0:
        rows.append({"check": "missing file", "detail": "Irrigation_*.csv", "action": "block affected totals"})
    dup = units.duplicated(KEY, keep=False)
    if dup.any():
        rows.append({"check": "duplicate keys", "detail": f"{int(dup.sum())} rows", "action": "block"})
    if "Area_ha" in units:
        bad = units["Area_ha"].isna() | (units["Area_ha"] < min_area)
        for site, n in units[bad].groupby("Libelle Site").size().items():
            rows.append({"check": "invalid area", "detail": f"{site}: {n} unit(s)", "action": "mark site total incomplete"})
    return pd.DataFrame(rows, columns=["check", "detail", "action"])


def forecast_time_flags(forecast: pd.DataFrame, max_missing_history: float = 0.15, previous: pd.DataFrame | None = None) -> dict:
    """Missing-history rate, unseen categories, review rate and level versus the reference rule."""
    reason = forecast["review_reason"].fillna("")
    flags = {
        "units": int(len(forecast)),
        "missing_area_rate": float(reason.str.contains("area missing").mean()),
        "missing_history_rate": float(reason.str.contains("no previous").mean()),
        "unseen_site_variety_rate": float(reason.str.contains("not seen").mean()),
        "needs_review_rate": float((forecast["review_status"] != "ok").mean()),
        "forecast_vs_reference_pct": float((forecast["predicted_kg"].sum() / forecast["reference_kg"].sum() - 1) * 100),
    }
    flags["alert_missing_history"] = flags["missing_history_rate"] > max_missing_history
    if previous is not None:
        flags["change_vs_previous_forecast_pct"] = float((forecast["predicted_kg"].sum() / previous["predicted_kg"].sum() - 1) * 100)
    return flags


def link_actuals(frozen: pd.DataFrame, actuals: pd.Series, baseline_col: str = "reference_kg") -> pd.DataFrame:
    """Join actual kg to a frozen forecast by the stable key ``unit_id``; compare model, planner and baseline per site."""
    f = frozen.copy()
    f["Tonnage_kg"] = f["unit_id"].map(actuals)
    f["planner_kg"] = f["predicted_kg"] + f["planner_adjustment_kg"].fillna(0)
    g = f.dropna(subset=["Tonnage_kg"])
    out = (
        site_table(g, "predicted_kg")
        .set_index("Libelle Site")[["actual_kg", "signed_error_kg"]]
        .rename(columns={"signed_error_kg": "model_err_kg"})
    )
    out["planner_err_kg"] = site_table(g, "planner_kg").set_index("Libelle Site")["signed_error_kg"]
    out["baseline_err_kg"] = site_table(g, baseline_col).set_index("Libelle Site")["signed_error_kg"]
    out.attrs["units_without_actuals"] = int(f["Tonnage_kg"].isna().sum())
    return out.reset_index()


def load_actuals(cfg: dict, campaign: str, path: str | Path | None = None, units: pd.DataFrame | None = None) -> pd.Series | None:
    """Actual kg per ``unit_id`` from a CSV (monthly ``Tonnage (Kg)`` or unit-level ``Tonnage_kg``), or from labelled data."""
    p = Path(path) if path else cfg.get("actuals_file")
    if p:
        if not Path(p).exists():
            raise FileNotFoundError(f"actuals file {p} not found")
        a = pd.read_csv(p, dtype={"Num Parcelle": str})
        col = "Tonnage (Kg)" if "Tonnage (Kg)" in a.columns else "Tonnage_kg"
        if col not in a.columns:
            raise DataError(f"{p}: expected a 'Tonnage (Kg)' or 'Tonnage_kg' column")
        a = a[a["Campagne"] == campaign]
        a["unit_id"] = a["Campagne"] + "|" + a["Libelle Site"] + "|" + a["Num Parcelle"]
        s = a.groupby("unit_id")[col].sum()
        return s if len(s) else None
    if units is not None:
        u = units[(units["Campagne"] == campaign) & (units["split"] == "train")]
        if len(u):
            return u.set_index("unit_id")["Tonnage_kg"]
    return None


def run_monitor(cfg: dict, forecast_path: str | Path, actuals_path: str | Path | None = None) -> dict:
    """Write ``monitoring_report.md`` and ``monitoring.json`` next to the other reports."""
    from .backtest import Workspace

    fp = Path(forecast_path)
    if not fp.exists():
        raise FileNotFoundError(f"forecast file {fp} not found. Run `python -m citrus.predict` first.")
    fdf = pd.read_csv(fp, dtype={"Num Parcelle": str})
    meta_p = fp.with_name(fp.stem + "_metadata.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    campaign = fdf["Campagne"].iloc[0]
    div = cfg["units"]["display_divisor"]
    lines = [f"# Monitoring report: {campaign}\n"]
    if cfg.get("synthetic"):
        lines.append("> SYNTHETIC DATA: nothing below is a real result.\n")
    result: dict = {"campaign": campaign, "model_version": fdf["model_version"].iloc[0], "forecast_file": rel_path(fp)}

    ws = None
    try:
        ws = Workspace.open(cfg)
    except (FileNotFoundError, DataError) as e:
        lines.append(f"Input data unavailable ({e}): input checks and previous-production comparison skipped.\n")
    lines.append(
        "## Traceability\n"
        + "\n".join(
            f"- {k}: {meta.get(k, fdf[k].iloc[0] if k in fdf else 'n/a')}"
            for k in ("model_version", "config_hash", "dataset_hash", "forecast_cutoff", "forecast_date")
        )
        + "\n"
    )

    if ws is not None:
        feats = ws.features([campaign], [c for c in cfg["campaigns"]["labelled"] if c != campaign])
        chk = pre_forecast_checks(cfg["data_dir"], feats, cfg["fallback"]["min_area_ha"])
        result["input_checks"] = chk.to_dict("records")
        lines.append("## Input data quality\n" + (md_table(chk) if len(chk) else "No blocking issue.") + "\n")
        miss = feats[["Area_ha", "Age", "Prod_N1", "Prod_N2", "Yield_N1", "Irr_cut_m3", "NPK_cut_per_ha"]].isna().mean().round(3)
        result["feature_missing_rates"] = miss.to_dict()
        lines.append(
            "## Missing feature rates (forecast units)\n"
            + md_table(miss.rename("missing_rate").reset_index().rename(columns={"index": "feature"}))
            + "\n"
        )

    flags = forecast_time_flags(fdf, cfg["monitoring"]["max_missing_history_rate"])
    result["flags"] = flags
    lines.append(
        "## Forecast flags\n" + "\n".join(f"- {k}: {v:.3g}" if isinstance(v, float) else f"- {k}: {v}" for k, v in flags.items()) + "\n"
    )
    inc = sorted(fdf.loc[~fdf["site_total_complete"].astype(bool), "Libelle Site"].unique())
    result["incomplete_sites"] = inc
    lines.append(f"**Incomplete site totals** (missing parcel area, do not book on them): {', '.join(inc) if inc else 'none'}\n")
    q = fdf["predicted_kg"].describe(percentiles=[0.1, 0.5, 0.9]).round(0)
    lines.append(
        f"## Forecast distribution\nTotal {fdf['predicted_kg'].sum() / div:,.0f} t over {len(fdf)} units. Per-unit kg: "
        + ", ".join(f"{k}={v:,.0f}" for k, v in q.items() if k != "count")
        + "\n"
    )

    if ws is not None:
        prev_c = [c for c in cfg["campaigns"]["labelled"] if c < campaign][-1:] or None
        if prev_c:
            pu = ws.units[(ws.units.Campagne == prev_c[0]) & (ws.units.split == "train")].groupby("Libelle Site")["Tonnage_kg"].sum()
            cur = fdf.groupby("Libelle Site")["predicted_kg"].sum()
            cmp_ = pd.DataFrame({"previous_actual_t": pu / div, "forecast_t": cur / div}).dropna()
            cmp_["change_pct"] = ((cmp_.forecast_t / cmp_.previous_actual_t - 1) * 100).round(0)
            tot = float(cur.sum() / pu.sum() - 1) * 100
            result["change_vs_previous_production_pct"] = round(tot, 1)
            lines.append(
                f"## Comparison with previous production ({prev_c[0]})\nTotal forecast is {tot:+.0f}% versus last campaign's actual (sites present in both: see table).\n\n"
                + md_table(cmp_.round(1).reset_index())
                + "\n"
            )

    actual = load_actuals(cfg, campaign, actuals_path, ws.units if ws is not None else None)
    if actual is None:
        result["evaluation"] = "unavailable"
        lines.append(
            f"## Evaluation\nActual production for {campaign} is not available: the forecast stays UNSCORED. "
            "No accuracy is claimed. Rerun this command with `--actuals <file>` after harvest.\n"
        )
    else:
        link = link_actuals(fdf, actual)
        p = fdf.assign(Tonnage_kg=fdf["unit_id"].map(actual)).dropna(subset=["Tonnage_kg"])
        p["ok"] = True
        m = summarise(p, "predicted_kg", "ok")
        m["unit_coverage_of_forecast"] = round(len(p) / len(fdf), 3)
        m["baseline_site_mae_t"] = summarise(p, "reference_kg", "ok")["site_mae_t"]
        result["evaluation"] = {k: round(float(v), 3) for k, v in m.items()}
        lines.append(
            "## Evaluation (actual vs predicted, by stable unit key)\n"
            + md_table(pd.DataFrame([result["evaluation"]]))
            + "\n\n"
            + md_table(
                link.assign(**{c: (link[c] / div).round(1) for c in link.columns[1:]}).rename(columns=lambda c: c.replace("_kg", "_t"))
            )
            + "\n"
            + f"\nUnits without actuals: {link.attrs['units_without_actuals']}. The original forecast is untouched; human adjustments are compared separately.\n"
        )

    out = ensure_dir(Path(cfg["output_dir"]))
    (out / "monitoring_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "monitoring.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    log.info("monitoring report -> %s (evaluation: %s)", out / "monitoring_report.md", "unavailable" if actual is None else "done")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m citrus.monitor", description="Monitor a forecast and evaluate it when actuals exist")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--forecast", help="forecast CSV (default: <output_dir>/forecast_<campaign>.csv)")
    ap.add_argument("--actuals", help="CSV with Campagne, Libelle Site, Num Parcelle and Tonnage (Kg)/Tonnage_kg")
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    fp = a.forecast or Path(cfg["output_dir"]) / f"forecast_{cfg['campaigns']['forecast'].replace('/', '-')}.csv"
    try:
        run_monitor(cfg, fp, a.actuals)
    except (FileNotFoundError, DataError) as e:
        log.error("Monitoring failed: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
