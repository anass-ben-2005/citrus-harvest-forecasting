"""Generate a small SYNTHETIC data set with the same file schema as the competition data.

Everything here is invented: it exists so that the pipeline can be demonstrated, tested and run in CI
without confidential data. Metrics computed on it are NOT real results.

Built-in edge cases (to exercise validation and flags):
  * a parcel with two Parcellaire rows in one campaign (partial replanting)
  * parcels with no Parcellaire record in one campaign (area unknown)
  * a parcel that first appears in the forecast campaign (no history)
  * a variety that first appears in the forecast campaign (unseen category)
  * one impossible irrigation value and one negative N value
  * a season-wide yield shock (1.0, 1.6, 0.8, 0.85 x) so errors look like the real problem
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CAMPAIGNS = ["20/21", "21/22", "22/23", "23/24", "24/25"]
SEASON_EFFECT = {"20/21": 1.0, "21/22": 1.6, "22/23": 0.8, "23/24": 0.85, "24/25": 1.0}
VARIETY_YIELD = {"Variete1": 28_000, "Variete2": 22_000, "Variete3": 17_000, "Variete4": 31_000, "Variete5": 12_000, "Variete6": 25_000}


def generate(out_dir: str | Path, seed: int = 7, n_sites: int = 8, parcels_per_site: int = 9) -> Path:
    """Write train/test/Parcellaire/Apports/Irrigation_*.csv and actuals_24-25.csv into ``out_dir``."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    varieties = list(VARIETY_YIELD)
    parcels = []
    for s in range(1, n_sites + 1):
        for k in range(parcels_per_site):
            v = varieties[(s + k) % 5]  # Variete6 stays unseen until 24/25
            parcels.append(
                dict(
                    site=f"Site {s}",
                    region=f"REGION{(s % 3) + 1}",
                    ferme=f"Ferme {s}",
                    parcel=f"{s}{k:02d}0",
                    variety=v,
                    area=float(np.round(rng.uniform(1.5, 25), 2)),
                    plant=int(rng.integers(1995, 2018)),
                    first=0 if k < parcels_per_site - 1 else (4 if s == 1 else 0),
                )
            )
    parcels.append(dict(site="Site 2", region="REGION3", ferme="Ferme 2", parcel="2990", variety="Variete6", area=6.0, plant=2012, first=4))
    tr, te, pc, irr, npk, act = [], [], [], [], [], []
    for ci, c in enumerate(CAMPAIGNS):
        y0 = 2000 + int(c[:2])
        for p in parcels:
            if ci < p["first"]:
                continue
            age = (y0 + 1) - p["plant"]
            age_f = float(np.clip(0.4 + age / 18, 0.4, 1.15))
            total = p["area"] * VARIETY_YIELD[p["variety"]] * age_f * SEASON_EFFECT[c] * rng.lognormal(0, 0.25)
            base = dict(
                Campagne=c,
                Region=p["region"],
                **{
                    "Code Ferme": p["ferme"],
                    "Libelle Site": p["site"],
                    "Libelle Variete": p["variety"],
                    "Num Parcelle": p["parcel"],
                    "CodeTracabilite": "TR" + p["parcel"],
                },
            )
            area_rec = None if (p["parcel"] == "1010" and c == "22/23") else p["area"]  # no Parcellaire record
            if area_rec is not None:
                row = dict(
                    base,
                    **{
                        "Date Plantation": f"{p['plant']}-06-01 00:00:00.000",
                        "Date Arrachage": "2050-09-30",
                        "Porte Greffe": f"Porte Greffe{p['plant'] % 3}",
                        "Sup Debut Camp": area_rec,
                        "Sup Plantee": 0.0,
                        "Sup Arrachee": 0.0,
                        "Sup Fin Camp": area_rec,
                    },
                )
                if p["parcel"] == "1020" and c == "21/22":  # duplicated parcellaire key
                    pc.append(dict(row, **{"Sup Debut Camp": area_rec * 0.7, "Sup Fin Camp": area_rec * 0.7}))
                    row = dict(row, **{"Sup Debut Camp": area_rec * 0.3, "Sup Fin Camp": area_rec * 0.3, "Sup Plantee": area_rec * 0.3})
                pc.append(row)
            months = sorted(rng.choice(12, size=int(rng.integers(2, 6)), replace=False))
            shares = rng.dirichlet(np.ones(len(months)))
            for m, sh in zip(months, shares):
                month = (9 + m) % 12 + 1  # m = 0 is October
                d = pd.Timestamp(year=y0 if month >= 10 else y0 + 1, month=month, day=1)
                rec = dict(base, Date=d.date().isoformat())
                if c == "24/25":
                    te.append(dict(rec, id=0, **{"Tonnage (Kg)": np.nan}))
                    act.append(
                        dict(Campagne=c, **{"Libelle Site": p["site"], "Num Parcelle": p["parcel"], "Tonnage (Kg)": round(total * sh)})
                    )
                else:
                    tr.append(dict(rec, id=0, **{"Tonnage (Kg)": max(1.0, round(total * sh))}))
            if rng.random() > 0.08:  # some parcels lack irrigation records
                for day in range(0, 360, 12):
                    d = pd.Timestamp(year=y0, month=10, day=1) + pd.Timedelta(days=day)
                    irr.append(dict(base, Date=d.date().isoformat(), Eau_m3=round(float(p["area"] * rng.uniform(5, 40)), 2)))
            for day in (5, 40, 90, 150):
                d = pd.Timestamp(year=y0, month=10, day=1) + pd.Timedelta(days=day)
                npk.append(
                    dict(
                        base,
                        Date=d.date().isoformat(),
                        N=round(float(rng.uniform(5, 60)), 2),
                        P=round(float(rng.uniform(0, 40)), 2),
                        K=round(float(rng.uniform(5, 90)), 2),
                    )
                )
    irr[7]["Eau_m3"] = 182_474.0  # impossible value, must be dropped
    npk[3]["N"] = -4.2  # negative value, must be clipped
    for name, rows in (("train.csv", tr), ("test.csv", te)):
        df = pd.DataFrame(rows).sort_values(["Campagne", "Num Parcelle", "Date"]).reset_index(drop=True)
        df["id"] = np.arange(len(df)) + (0 if name == "train.csv" else len(tr))
        df.to_csv(out / name, index=False)
    pd.DataFrame(pc).to_csv(out / "Parcellaire.csv", index=False)
    pd.DataFrame(npk).to_csv(out / "Apports_N_P_K.csv", index=False)
    irr_df = pd.DataFrame(irr).rename(columns={"Eau_m3": "Qté eau (m3)"})
    for i, c in enumerate(CAMPAIGNS, start=1):
        irr_df[irr_df.Campagne == c].to_csv(out / f"Irrigation_{i}.csv", index=False, encoding="utf-8")
    pd.DataFrame(act).to_csv(out / "actuals_24-25.csv", index=False)
    (out / "README.txt").write_text(
        "SYNTHETIC DATA generated by citrus.synthetic. Not real production data; metrics on it are not results.\n", encoding="utf-8"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m citrus.synthetic", description="Generate the synthetic sample data set")
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    print("written", generate(a.out, a.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
