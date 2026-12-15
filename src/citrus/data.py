"""Load raw files, validate keys and build ONE table with ONE row per forecast unit.

Forecast unit = (Campagne, Num Parcelle, Libelle Site): one parcel, one packing site, one
campaign. The raw ``train.csv`` has one row per parcel x harvest month; targets are summed
to the unit (kg). Harvest dates are never used as features (they are future information).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .validation import KEY, SCHEMA, DataError, check_columns, validate_keys

TARGET = "Tonnage (Kg)"
HIST_KEY = ["Num Parcelle", "Libelle Site"]
FIXED_FILES = ["train.csv", "test.csv", "Parcellaire.csv", "Apports_N_P_K.csv"]


def input_files(data_dir: str | Path) -> list[str]:
    """Fixed files plus every ``Irrigation_*.csv`` present (one file per campaign in the competition data)."""
    return FIXED_FILES + sorted(p.name for p in Path(data_dir).glob("Irrigation_*.csv"))


@dataclass
class Raw:
    train: pd.DataFrame
    test: pd.DataFrame
    parcellaire: pd.DataFrame
    irrigation: pd.DataFrame
    npk: pd.DataFrame


def campaign_start_year(c: str) -> int:
    return 2000 + int(c.split("/")[0])


def campaign_end_year(c: str) -> int:
    return 2000 + int(c.split("/")[1])


def cutoff_date(campaign: str, cutoff_cfg: dict) -> pd.Timestamp:
    """Forecast date of a campaign, e.g. 23/24 + (12, 1) -> 2023-12-01."""
    return pd.Timestamp(year=campaign_start_year(campaign), month=cutoff_cfg["month"], day=cutoff_cfg["day"])


def _read(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"Num Parcelle": str}, **kw)


def load_raw(data_dir: str | Path) -> Raw:
    """Read all input CSVs, check their schema and normalise types (parcel ids are text)."""
    d = Path(data_dir)
    irr_files = input_files(d)[len(FIXED_FILES) :]
    missing = [f for f in FIXED_FILES if not (d / f).exists()] + ([] if irr_files else ["Irrigation_*.csv"])
    if missing:
        raise FileNotFoundError(f"Missing input files in {d}: {missing}")
    tables = {f: _read(d / f) for f in FIXED_FILES}
    irr = pd.concat([_read(d / f) for f in irr_files], ignore_index=True)
    for name, df in [*tables.items(), ("Irrigation_*.csv", irr)]:
        check_columns(df, SCHEMA[name], name)
    # the water column name contains an accent that is mangled on some platforms
    irr = irr.rename(columns={c: "Eau_m3" for c in irr.columns if str(c).startswith("Qt")})
    irr["Date"] = pd.to_datetime(irr["Date"], errors="coerce")
    npk = tables["Apports_N_P_K.csv"]
    npk["Date"] = pd.to_datetime(npk["Date"], errors="coerce")
    parc = tables["Parcellaire.csv"]
    for c in ["Date Plantation", "Date Arrachage"]:
        parc[c] = pd.to_datetime(parc[c], errors="coerce")
    return Raw(tables["train.csv"], tables["test.csv"], parc, irr, npk)


def input_manifest(data_dir: str | Path, cutoff_cfg: dict | None = None) -> dict:
    """Versioned manifest: sha256, rows, columns per file, plus unit and cutoff rules."""
    d = Path(data_dir)
    files = {}
    for f in input_files(d):
        p = d / f
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        df = pd.read_csv(p, nrows=None)
        files[f] = {"sha256": h, "rows": int(len(df)), "columns": list(map(str, df.columns))}
    return {
        "files": files,
        "units": {
            "target": "kg per (Campagne, Num Parcelle, Libelle Site), summed over harvest months",
            "area": "hectares",
            "water": "m3",
            "npk": "kg-equivalents as supplied (unitless totals)",
        },
        "cutoff_rule": cutoff_cfg or {},
        "manifest_hash": hashlib.sha256(json.dumps({k: v["sha256"] for k, v in files.items()}, sort_keys=True).encode()).hexdigest(),
    }


def build_units(raw: Raw) -> pd.DataFrame:
    """One row per forecast unit, train (with kg target) and test (target NaN)."""
    tr = raw.train.copy()
    tr["split"] = "train"
    te = raw.test.copy()
    te["split"] = "test"
    allr = pd.concat([tr, te], ignore_index=True)
    attrs = ["Region", "Code Ferme", "Libelle Variete", "CodeTracabilite"]
    # every attribute must be unique within a unit, otherwise the unit definition is wrong
    for a in attrs:
        if (allr.groupby(KEY)[a].nunique() > 1).any():
            raise DataError(f"unit {KEY} is not unique with respect to {a}")
    g = allr.groupby(KEY, sort=True)
    units = g[attrs + ["split"]].first().reset_index()
    units["n_split"] = g["split"].nunique().values
    if (units["n_split"] > 1).any():
        raise DataError("a unit appears in both train and test")
    units = units.drop(columns="n_split")
    units["Tonnage_kg"] = g[TARGET].apply(lambda s: s.sum(min_count=1)).values
    units.loc[units["split"] == "test", "Tonnage_kg"] = np.nan
    units["unit_id"] = units["Campagne"] + "|" + units["Libelle Site"] + "|" + units["Num Parcelle"]
    validate_keys(units, ["unit_id"], "units")
    # reconciliation of target totals with the raw monthly file
    chk = tr.groupby("Campagne")[TARGET].sum().sub(units[units.split == "train"].groupby("Campagne")["Tonnage_kg"].sum()).abs().max()
    if chk > 1e-6:
        raise DataError(f"target totals differ after aggregation by {chk} kg")
    return units


def parcellaire_by_unit(parc: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Parcellaire to (campaign, parcel, site, variety).

    The raw file holds several rows for a parcel when part of it was uprooted or replanted
    during the campaign; areas are summed and planting year is area-weighted.
    """
    p = parc.copy()
    p["plant_year"] = p["Date Plantation"].dt.year
    p["w"] = p["Sup Debut Camp"].where(p["Sup Debut Camp"] > 0, p["Sup Fin Camp"]).clip(lower=1e-6)
    p["wy"] = p["plant_year"] * p["w"]
    g = p.groupby(KEY + ["Libelle Variete"], sort=True)
    out = g.agg(
        Area_start=("Sup Debut Camp", "sum"), Area_end=("Sup Fin Camp", "sum"), w=("w", "sum"), wy=("wy", "sum"), n_parc_rows=("w", "size")
    ).reset_index()
    out["Plant_year"] = out["wy"] / out["w"]
    out["Porte Greffe"] = g["Porte Greffe"].first().values
    return out.drop(columns=["w", "wy"])


def attach_parcellaire(units: pd.DataFrame, parc_units: pd.DataFrame) -> pd.DataFrame:
    return units.merge(parc_units, on=KEY + ["Libelle Variete"], how="left", validate="many_to_one")
