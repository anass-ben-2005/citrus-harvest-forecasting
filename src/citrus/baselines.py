"""Two simple statistical baselines that need no model training.

B0 (last-known production): reuse the parcel's last known production when its area is comparable;
    otherwise training median yield per hectare x current area.
B1 (site x variety yield): training median kg/ha for the same site and variety x current area,
    falling back to variety, then to the global training median.

Both return (prediction_kg, ok) where ``ok`` is False when a fallback or an invalid area was used.
A unit with missing area gets the training median kg per unit of the group and is flagged.
"""

from __future__ import annotations

import pandas as pd


def _yields(train: pd.DataFrame) -> pd.DataFrame:
    t = train.dropna(subset=["Tonnage_kg", "Area_ha"]).copy()
    t = t[t["Area_ha"] > 0]
    t["y"] = t["Tonnage_kg"] / t["Area_ha"]
    return t


class YieldTable:
    """Median yield tables learned on the training units only."""

    def __init__(self, train: pd.DataFrame):
        t = _yields(train)
        self.global_y = float(t["y"].median())
        self.by_var = t.groupby("Libelle Variete")["y"].median().to_dict()
        self.by_sv = t.groupby(["Libelle Site", "Libelle Variete"])["y"].median().to_dict()
        tt = train.dropna(subset=["Tonnage_kg"])
        self.unit_global = float(tt["Tonnage_kg"].median())
        self.unit_sv = tt.groupby(["Libelle Site", "Libelle Variete"])["Tonnage_kg"].median().to_dict()
        self.unit_var = tt.groupby("Libelle Variete")["Tonnage_kg"].median().to_dict()

    def yield_sv(self, site: str, var: str) -> tuple[float, bool]:
        if (site, var) in self.by_sv:
            return self.by_sv[(site, var)], True
        if var in self.by_var:
            return self.by_var[var], False
        return self.global_y, False

    def unit_fallback(self, site: str, var: str) -> float:
        return self.unit_sv.get((site, var), self.unit_var.get(var, self.unit_global))


def benchmark_b1(units: pd.DataFrame, table: YieldTable) -> pd.DataFrame:
    pred, ok = [], []
    for site, var, area in zip(units["Libelle Site"], units["Libelle Variete"], units["Area_ha"]):
        if pd.isna(area) or area <= 0:
            pred.append(table.unit_fallback(site, var))
            ok.append(False)
        else:
            y, exact = table.yield_sv(site, var)
            pred.append(y * area)
            ok.append(True)
    return pd.DataFrame({"pred_kg": pred, "ok": ok}, index=units.index)


def benchmark_b0(units: pd.DataFrame, table: YieldTable, lo: float = 0.8, hi: float = 1.25) -> pd.DataFrame:
    pred, ok = [], []
    for _, r in units.iterrows():
        area, lp, la = r["Area_ha"], r.get("Last_prod"), r.get("Last_area")
        if pd.isna(area) or area <= 0:
            pred.append(table.unit_fallback(r["Libelle Site"], r["Libelle Variete"]))
            ok.append(False)
        elif pd.notna(lp) and pd.notna(la) and la > 0 and lo <= area / la <= hi:
            pred.append(lp)
            ok.append(True)
        else:
            pred.append(table.global_y * area)
            ok.append(True)  # plan: global median yield x area
    return pd.DataFrame({"pred_kg": pred, "ok": ok}, index=units.index)
