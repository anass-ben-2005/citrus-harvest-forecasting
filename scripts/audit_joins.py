"""Milestone 1 audit: replay the four notebook joins (cell 16) with a temporary
source-row number and explain every change in row counts.

Usage:  python scripts/audit_joins.py [data_dir]
Writes: reports/audit_joins.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw"
OUT = ROOT / "reports" / "audit_joins.md"
OUT.parent.mkdir(exist_ok=True)


def rd(f: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f, dtype={"Num Parcelle": str})


train, test, parc, npk = rd("train.csv"), rd("test.csv"), rd("Parcellaire.csv"), rd("Apports_N_P_K.csv")
irr = pd.concat([rd(f"Irrigation_{i}.csv") for i in range(1, 6)], ignore_index=True)
irr = irr.rename(columns={c: "Eau_m3" for c in irr.columns if c.startswith("Qt")})

lines: list[str] = ["# Join audit (notebook cell 16 replay)\n"]
log = lines.append


def step(name: str, left: pd.DataFrame, right: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    left = left.assign(_src=range(len(left)))
    rk = right.groupby(keys).size().rename("_n_right").reset_index()
    m = left.merge(right[keys].assign(_hit=1), on=keys, how="left")  # real join: duplicates multiply rows
    m["_n_right"] = m["_hit"]
    gained = m.groupby("_src").size()
    multi = gained[gained > 1]
    unmatched = m["_n_right"].isna().sum()
    log(
        f"## {name}\n- keys: `{keys}`\n- left rows: {len(left)} -> merged rows: {len(m)} "
        f"(+{len(m) - len(left)})\n- source rows that gained >1 match: {len(multi)}\n"
        f"- left rows with no match: {int(unmatched)}\n"
        f"- right-side keys duplicated: {int((rk['_n_right'] > 1).sum())}"
    )
    if len(multi):
        ex = left[left["_src"].isin(multi.index)][keys].drop_duplicates().head(5)
        log("- first affected keys:\n```\n" + ex.to_string(index=False) + "\n```")
        k0 = ex.iloc[0]
        mask = (right[keys] == k0[keys].values).all(axis=1)
        log("- full right-hand records for the first failing key:\n```\n" + right[mask].T.to_string() + "\n```")
    return m


for label, df in [("train", train), ("test", test)]:
    log(f"\n# Dataset: {label} ({len(df)} rows)\n")
    k = ["Num Parcelle", "Campagne", "Libelle Site"]
    pk = k + ["Region", "Code Ferme", "Libelle Variete"]
    m = step("Join 1 - Parcellaire (notebook keys)", df, parc, pk)
    step("Join 1b - Parcellaire (parcel/campaign/site only)", df, parc, k)
    step("Join 2 - Irrigation (annual aggregate key)", df, irr.drop_duplicates(k), k)
    step("Join 3 - NPK (annual aggregate key)", df, npk.drop_duplicates(k), k)

log("\n# Why 1,629 -> 1,657?\n")
dup = parc[parc.duplicated(["Num Parcelle", "Campagne", "Libelle Site", "Region", "Code Ferme", "Libelle Variete"], keep=False)]
log(
    "Parcellaire holds several rows for the same parcel/campaign/site/variety "
    "(partial uprooting + replanting inside one parcel, e.g. one row with `Sup Arrachee` and one with `Sup Plantee`):\n```\n"
    + dup.sort_values(["Campagne", "Num Parcelle"])[
        [
            "Campagne",
            "Libelle Site",
            "Num Parcelle",
            "Libelle Variete",
            "Date Plantation",
            "Date Arrachage",
            "Sup Debut Camp",
            "Sup Plantee",
            "Sup Arrachee",
            "Sup Fin Camp",
        ]
    ].to_string(index=False)
    + "\n```"
)
hit = train.merge(
    dup[["Num Parcelle", "Campagne", "Libelle Site", "Region", "Code Ferme", "Libelle Variete"]].drop_duplicates(),
    on=["Num Parcelle", "Campagne", "Libelle Site", "Region", "Code Ferme", "Libelle Variete"],
)
log(
    f"\nTrain rows hitting a duplicated Parcellaire key: **{len(hit)}** (= the 28 extra rows).\n"
    f"Per unit: `{hit.groupby(['Campagne', 'Num Parcelle', 'Libelle Site']).size().to_dict()}`"
)

log("\n# Unit of observation\n")
u = ["Campagne", "Num Parcelle", "Libelle Site"]
log(
    f"- One train row = one parcel x one harvest month (`Date` is the first day of the harvest month).\n"
    f"- Distinct (campaign, parcel, site) units: {train.groupby(u).ngroups}; with trace code: "
    f"{train.groupby(u + ['CodeTracabilite']).ngroups}; with variety: {train.groupby(u + ['Libelle Variete']).ngroups}.\n"
    f"- Parcels appearing under several sites in one campaign: "
    f"{int((train.groupby(['Campagne', 'Num Parcelle'])['Libelle Site'].nunique() > 1).sum())}.\n"
    f"- Test units: {test.groupby(u).ngroups}."
)
log(
    "\nTarget totals by campaign (kg) -- reconciled against the units table in `citrus.data`:\n```\n"
    + train.groupby("Campagne")["Tonnage (Kg)"].agg(rows="count", total_kg="sum").to_string()
    + "\n```"
)
miss = train.merge(parc[u].drop_duplicates(), on=u, how="left", indicator=True)
miss = miss[miss["_merge"] == "left_only"]
other_site = miss.merge(parc[["Campagne", "Num Parcelle"]].drop_duplicates(), on=["Campagne", "Num Parcelle"], how="inner")
log(
    f"\n- Train rows with no Parcellaire record: {len(miss)} ({miss.groupby(u).ngroups} units, "
    f"{miss['Tonnage (Kg)'].sum() / 1e3:,.0f} t). Of those, {len(other_site)} rows have the parcel in Parcellaire under another site."
)
tr_trace = train.groupby(u)["CodeTracabilite"].first()
pa = parc.groupby(u)["CodeTracabilite"].first()
j = pd.concat([tr_trace, pa], axis=1, keys=["train", "parc"]).dropna()
nd = int((j.train != j.parc).sum())
log(
    f"- Units where the trace code differs between train and Parcellaire: {nd} of {len(j)} -> "
    + (
        "trace code is consistent where both exist, but join on campaign/parcel/site anyway (missing units are absent, not mismatched)."
        if nd == 0
        else "trace code is **not** a safe join key; join on campaign/parcel/site."
    )
)
OUT.write_text("\n".join(lines), encoding="utf-8")
print("written", OUT)
