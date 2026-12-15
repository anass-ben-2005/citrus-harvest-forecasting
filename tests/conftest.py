"""Small synthetic data set: 2 sites, 4 campaigns (3 labelled + 1 to forecast), an unseen variety,
a parcel without history, a duplicated Parcellaire row. No real competition data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citrus.backtest import Workspace  # noqa: E402
from citrus.config import load_config  # noqa: E402
from citrus.data import Raw, build_units, parcellaire_by_unit  # noqa: E402

CAMPS = ["20/21", "21/22", "22/23", "23/24"]


def make_raw(seed: int = 0) -> Raw:
    rng = np.random.default_rng(seed)
    parcels = [  # parcel, site, variety, area, plant year
        ("100", "Site A", "V1", 5.0, 2005),
        ("101", "Site A", "V1", 8.0, 2010),
        ("102", "Site A", "V2", 3.0, 2000),
        ("200", "Site B", "V2", 6.0, 2008),
        ("201", "Site B", "V1", 4.0, 2012),
        ("202", "Site B", "V3", 2.0, 2015),
    ]
    tr_rows, te_rows, pc_rows, irr_rows, npk_rows = [], [], [], [], []
    for ci, c in enumerate(CAMPS):
        sy = 2000 + int(c[:2])
        for p, s, v, a, py in parcels:
            if p == "202" and c == "20/21":  # parcel without history in the first campaign
                continue
            reg = "R1" if s == "Site A" else "R2"
            pc_rows.append(
                dict(
                    Campagne=c,
                    Region=reg,
                    **{
                        "Code Ferme": "F" + s[-1],
                        "Libelle Site": s,
                        "Libelle Variete": v,
                        "Num Parcelle": p,
                        "CodeTracabilite": "TR" + p,
                        "Date Plantation": pd.Timestamp(py, 6, 1),
                        "Date Arrachage": pd.Timestamp(2050, 1, 1),
                        "Porte Greffe": "PG1",
                        "Sup Debut Camp": a,
                        "Sup Plantee": 0.0,
                        "Sup Arrachee": 0.0,
                        "Sup Fin Camp": a,
                    },
                )
            )
            base = dict(
                Campagne=c,
                Region=reg,
                **{"Code Ferme": "F" + s[-1], "Libelle Site": s, "Libelle Variete": v, "Num Parcelle": p, "CodeTracabilite": "TR" + p},
            )
            total = a * (9000 + 1000 * (ci % 2) * (1 if v == "V1" else -1)) * rng.uniform(0.9, 1.1)
            for m in (12, 1, 2):
                d = pd.Timestamp(sy + (m < 6), m, 1)
                row = dict(base, Date=d)
                if c == "23/24":
                    te_rows.append(dict(row, id=len(te_rows), **{"Tonnage (Kg)": np.nan}))
                else:
                    tr_rows.append(dict(row, id=len(tr_rows), **{"Tonnage (Kg)": total / 3}))
            for m, day in [(10, 15), (11, 20), (2, 10), (6, 5)]:  # before AND after a 1 Dec cutoff
                d = pd.Timestamp(sy + (m < 6), m, day)
                irr_rows.append(dict(base, Date=d, Eau_m3=100.0 * a))
                npk_rows.append(dict(base, Date=d, N=10.0, P=5.0, K=7.0))
    # duplicated Parcellaire row (partial replanting) for parcel 101 in 21/22
    dup = [r for r in pc_rows if r["Num Parcelle"] == "101" and r["Campagne"] == "21/22"][0].copy()
    dup["Sup Debut Camp"], dup["Sup Fin Camp"] = 1.0, 1.0
    pc_rows.append(dup)
    return Raw(pd.DataFrame(tr_rows), pd.DataFrame(te_rows), pd.DataFrame(pc_rows), pd.DataFrame(irr_rows), pd.DataFrame(npk_rows))


@pytest.fixture()
def raw() -> Raw:
    return make_raw()


@pytest.fixture()
def ws(raw) -> Workspace:
    cfg = load_config()
    return Workspace(cfg, raw, build_units(raw), parcellaire_by_unit(raw.parcellaire))
