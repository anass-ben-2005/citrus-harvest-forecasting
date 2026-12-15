"""Input validation: schema checks, key checks and a data-quality report.

Blocking problems raise ``DataError`` with an actionable message. Non-blocking problems (a parcel
without area, an irrigation outlier) are *warnings* that the forecast carries forward as flags.

CLI: ``python -m citrus.validate --config configs/default.yaml``  (exit code 1 if blocking errors)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

log = logging.getLogger("citrus.validation")

KEY = ["Campagne", "Num Parcelle", "Libelle Site"]
UNIT_ATTRS = ["Region", "Code Ferme", "Libelle Variete", "CodeTracabilite"]
SCHEMA = {
    "train.csv": ["id", *KEY, *UNIT_ATTRS, "Date", "Tonnage (Kg)"],
    "test.csv": ["id", *KEY, *UNIT_ATTRS, "Date"],
    "Parcellaire.csv": [
        *KEY,
        *UNIT_ATTRS,
        "Date Plantation",
        "Date Arrachage",
        "Porte Greffe",
        "Sup Debut Camp",
        "Sup Plantee",
        "Sup Arrachee",
        "Sup Fin Camp",
    ],
    "Apports_N_P_K.csv": [*KEY, "Date", "N", "P", "K"],
    "Irrigation_*.csv": [*KEY, "Date", "Qt* eau (m3)"],
}


class DataError(ValueError):
    """Raised when an input violates an expected schema or key relationship."""


def validate_keys(df: pd.DataFrame, keys: list[str], what: str) -> None:
    """Raise if ``keys`` is not unique in ``df`` (an ambiguous duplicate would silently change totals)."""
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise DataError(
            f"{what}: {int(dup.sum())} rows share a non-unique key {keys}. "
            f"First: {df.loc[dup, keys].head(3).to_dict('records')}. Remove or merge the duplicates."
        )


def check_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    """Raise a DataError naming the missing columns of one table."""
    missing = []
    for col in required:
        if col.endswith("*") or "*" in col:
            prefix = col.split("*")[0]
            if not any(str(c).startswith(prefix) for c in df.columns):
                missing.append(col)
        elif col not in df.columns:
            missing.append(col)
    if missing:
        raise DataError(f"{name}: missing columns {missing}. Found: {list(map(str, df.columns))}")


def validate_parcel_file(df: pd.DataFrame, required: list[str], optional: dict, min_area: float = 0.05):
    """Validate a planner's parcel spreadsheet. Duplicates raise; missing areas are returned as issues."""
    check_columns(df, required, "parcel file")
    d = df.copy()
    d["Num Parcelle"] = d["Num Parcelle"].astype(str).str.strip()
    for c, v in optional.items():
        if c not in d.columns:
            d[c] = v
    d["Area_ha"] = pd.to_numeric(d["Area_ha"], errors="coerce")
    validate_keys(d, KEY, "Parcel file")
    bad = d["Area_ha"].isna() | (d["Area_ha"] < min_area)
    issues = pd.DataFrame(
        {
            "row": d.index[bad],
            "unit": (d.loc[bad, "Libelle Site"] + "/" + d.loc[bad, "Num Parcelle"]).to_numpy(),
            "issue": "missing or invalid area",
            "severity": "blocks site total",
        }
    )
    return d, issues


def data_quality_report(raw, units: pd.DataFrame, parc_units: pd.DataFrame, cfg: dict) -> dict:
    """Collect blocking errors and warnings about the inputs, with counts that can be monitored over time."""
    errors: list[str] = []
    warnings: list[str] = []
    lab = cfg["campaigns"]["labelled"]
    got = sorted(set(raw.train["Campagne"]))
    if got != sorted(lab):
        errors.append(f"configured labelled campaigns {lab} differ from campaigns in train.csv {got}")
    if cfg["campaigns"]["forecast"] not in set(raw.test["Campagne"]):
        errors.append(f"forecast campaign {cfg['campaigns']['forecast']} not found in test.csv")
    if (raw.train["Tonnage (Kg)"] < 0).any() or raw.train["Tonnage (Kg)"].isna().any():
        errors.append("train.csv contains negative or missing tonnage")
    if units["unit_id"].duplicated().any():
        errors.append("unit identifiers are not unique")
    tr, te = units[units["split"] == "train"], units[units["split"] == "test"]
    no_parc = units.merge(parc_units[[*KEY, "Libelle Variete"]], on=[*KEY, "Libelle Variete"], how="left", indicator=True)["_merge"].eq(
        "left_only"
    )
    dup_parc = int(raw.parcellaire.duplicated([*KEY, "Libelle Variete"], keep=False).sum())
    bad_area = int((raw.parcellaire["Sup Debut Camp"].fillna(0) <= 0).sum())
    irr_out = int((raw.irrigation["Eau_m3"] > 100_000).sum())
    neg_npk = int((raw.npk["N"] < 0).sum())
    if no_parc.any():
        warnings.append(f"{int(no_parc.sum())} units have no Parcellaire record (area unknown: flagged, site total incomplete)")
    if dup_parc:
        warnings.append(f"{dup_parc} Parcellaire rows share a unit key (partial uprooting/replanting): aggregated by summing areas")
    if irr_out:
        warnings.append(f"{irr_out} physically impossible irrigation values (>100,000 m3) dropped")
    if neg_npk:
        warnings.append(f"{neg_npk} negative N values clipped to 0")
    return {
        "status": "FAILED" if errors else ("PASSED_WITH_WARNINGS" if warnings else "PASSED"),
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "train_monthly_rows": int(len(raw.train)),
            "test_monthly_rows": int(len(raw.test)),
            "labelled_units": int(len(tr)),
            "forecast_units": int(len(te)),
            "units_without_parcellaire": int(no_parc.sum()),
            "parcellaire_rows_with_duplicate_key": dup_parc,
            "parcellaire_rows_without_start_area": bad_area,
            "irrigation_outliers": irr_out,
            "negative_n_values": neg_npk,
            "parcellaire_unit_rows": int(len(parc_units)),
        },
        "target_total_t_by_campaign": {c: round(float(v) / 1000, 1) for c, v in tr.groupby("Campagne")["Tonnage_kg"].sum().items()},
        "synthetic": bool(cfg.get("synthetic", False)),
    }


def run_validate(cfg: dict) -> dict:
    """Load and check all inputs, write ``data_quality_report.json``. Raises DataError/FileNotFoundError on blocking problems."""
    from .config import ensure_dir
    from .data import build_units, load_raw, parcellaire_by_unit

    raw = load_raw(cfg["data_dir"])
    rep = data_quality_report(raw, build_units(raw), parcellaire_by_unit(raw.parcellaire), cfg)
    out = ensure_dir(cfg["output_dir"]) / "data_quality_report.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for w in rep["warnings"]:
        log.warning(w)
    for e in rep["errors"]:
        log.error(e)
    log.info("data quality: %s -> %s", rep["status"], out)
    if rep["errors"]:
        raise DataError("; ".join(rep["errors"]))
    return rep


def main(argv: list[str] | None = None) -> int:
    from .config import DEFAULT_CONFIG, load_config, setup_logging

    ap = argparse.ArgumentParser(
        prog="python -m citrus.validate", description="Validate the input datasets and write data_quality_report.json"
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = ap.parse_args(argv)
    setup_logging()
    try:
        run_validate(load_config(a.config))
    except (FileNotFoundError, DataError) as e:
        log.error("Validation failed: %s", e)
        log.error("Fix the input files (expected schema: citrus/validation.py SCHEMA) or point CITRUS_DATA_DIR to the data folder.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
