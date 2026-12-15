"""Feature building shared by training, replay and prediction.

Two leakage rules are enforced by construction and covered by tests:

1. Irrigation / fertilizer records are filtered to ``Date < cutoff(campaign)`` BEFORE summing.
2. Production history comes only from the ``labels`` table passed in, restricted to campaigns
   strictly before the unit's own campaign. Labels of the campaign being forecast never enter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import HIST_KEY, KEY, Raw, campaign_end_year, campaign_start_year, cutoff_date

CAT_COLS = ["Region", "Libelle Site", "Libelle Variete", "Porte Greffe"]
M1_NUM = ["Area_ha", "Age", "Area_missing"]
M2_NUM = M1_NUM + [
    "Prod_N1",
    "Prod_N2",
    "Has_N1",
    "Has_N2",
    "Yield_N1",
    "Delta_N1_N2",
    "Prev_same_variety",
    "Site_Yield_N1",
    "Last_prod",
    "Last_gap",
]
M3_NUM = M2_NUM + [
    "Irr_cut_m3",
    "Irr_cut_per_ha",
    "N_cut",
    "P_cut",
    "K_cut",
    "NPK_cut_per_ha",
    "Irr_prev_per_ha",
    "NPK_prev_per_ha",
    "Inputs_cut_missing",
]
FEATURE_SETS = {"M1": M1_NUM + CAT_COLS, "M2": M2_NUM + CAT_COLS, "M3": M3_NUM + CAT_COLS}


def clean_inputs(raw: Raw) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Known data-quality fixes from the notebook (cell 7), applied without mutating ``raw``.
    Physically impossible irrigation values are dropped (not imputed)."""
    irr, npk = raw.irrigation.copy(), raw.npk.copy()
    bad_irr = irr["Eau_m3"] > 100_000
    irr = irr.loc[~bad_irr]
    for col in ["K", "P"]:
        m = npk[col] > 1000
        npk.loc[m, col] = npk.loc[m, col] / 10
    npk["N"] = npk["N"].clip(lower=0)
    return irr, npk, {"irrigation_outliers_dropped": int(bad_irr.sum())}


def _agg_cut(irr: pd.DataFrame, npk: pd.DataFrame, cutoff_cfg: dict) -> pd.DataFrame:
    """Same-campaign inputs recorded BEFORE the cutoff (filter first, then sum)."""
    cuts = {c: cutoff_date(c, cutoff_cfg) for c in set(irr["Campagne"]) | set(npk["Campagne"])}
    i = irr[irr["Date"] < irr["Campagne"].map(cuts)]
    n = npk[npk["Date"] < npk["Campagne"].map(cuts)]
    a = i.groupby(KEY).agg(Irr_cut_m3=("Eau_m3", "sum"), Irr_cut_records=("Eau_m3", "size")).reset_index()
    b = n.groupby(KEY).agg(N_cut=("N", "sum"), P_cut=("P", "sum"), K_cut=("K", "sum"), NPK_cut_records=("N", "size")).reset_index()
    return a.merge(b, on=KEY, how="outer")


def _agg_season(irr: pd.DataFrame, npk: pd.DataFrame) -> pd.DataFrame:
    """Full-campaign totals, later shifted by one campaign (known before the next campaign starts)."""
    a = irr.groupby(KEY)["Eau_m3"].sum().rename("Irr_season_m3")
    b = npk.assign(NPK=npk[["N", "P", "K"]].sum(axis=1)).groupby(KEY)["NPK"].sum().rename("NPK_season")
    return pd.concat([a, b], axis=1).reset_index()


def _prev_campaign(c: str, k: int = 1) -> str:
    s = campaign_start_year(c) - k
    return f"{s % 100:02d}/{(s + 1) % 100:02d}"


def history_features(units: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Production history N-1, N-2 and 'last known' from ``labels`` (campaign, parcel, site, kg, area, variety).

    ``labels`` must contain only completed campaigns reported by the forecast date. Rows of
    ``units`` are matched on (parcel, site); only campaigns strictly earlier are used.
    """
    L = labels.dropna(subset=["Tonnage_kg"]).copy()
    L["cs"] = L["Campagne"].map(campaign_start_year)
    out = units[["unit_id"]].copy()
    uc = units["Campagne"].map(campaign_start_year)
    base = units[HIST_KEY + ["Libelle Variete"]].copy()
    base["cs"] = uc.values
    base["unit_id"] = units["unit_id"].values
    for k in (1, 2):
        lk = L[HIST_KEY + ["cs", "Tonnage_kg", "Area_ha", "Libelle Variete"]].copy()
        lk["cs"] = lk["cs"] + k  # campaign that will use this history
        lk = lk.rename(columns={"Tonnage_kg": f"Prod_N{k}", "Area_ha": f"Area_N{k}", "Libelle Variete": f"Var_N{k}"})
        m = base.merge(lk, on=HIST_KEY + ["cs"], how="left", validate="many_to_one")
        out = out.merge(m[["unit_id", f"Prod_N{k}", f"Area_N{k}", f"Var_N{k}"]], on="unit_id", how="left")
    out["Has_N1"] = out["Prod_N1"].notna().astype(int)
    out["Has_N2"] = out["Prod_N2"].notna().astype(int)
    out["Yield_N1"] = out["Prod_N1"] / out["Area_N1"].where(out["Area_N1"] > 0)
    out["Delta_N1_N2"] = out["Prod_N1"] - out["Prod_N2"]
    v = units["Libelle Variete"].values
    out["Prev_same_variety"] = np.where(out["Prod_N1"].notna(), (out["Var_N1"].values == v).astype(float), np.nan)
    # last known production: the most recent earlier campaign with a label for the parcel
    Ls = L.sort_values("cs")
    last = []
    for (parcel, site), g in base.groupby(HIST_KEY):
        h = Ls[(Ls["Num Parcelle"] == parcel) & (Ls["Libelle Site"] == site)]
        for _, r in g.iterrows():
            e = h[h["cs"] < r["cs"]]
            if len(e):
                x = e.iloc[-1]
                last.append((r["unit_id"], x["Tonnage_kg"], x["Area_ha"], r["cs"] - x["cs"]))
            else:
                last.append((r["unit_id"], np.nan, np.nan, np.nan))
    lastdf = pd.DataFrame(last, columns=["unit_id", "Last_prod", "Last_area", "Last_gap"])
    out = out.merge(lastdf, on="unit_id", how="left")
    # site-level yield (kg/ha) of the previous campaign: captures a season-wide shift
    Ly = L[L["Area_ha"] > 0].groupby(["Libelle Site", "cs"]).agg(k=("Tonnage_kg", "sum"), a=("Area_ha", "sum")).reset_index()
    Ly["Site_Yield_N1"] = Ly["k"] / Ly["a"]
    Ly["cs"] += 1
    sy = base.merge(Ly[["Libelle Site", "cs", "Site_Yield_N1"]], on=["Libelle Site", "cs"], how="left")[["unit_id", "Site_Yield_N1"]]
    out = out.merge(sy, on="unit_id", how="left")
    return out.drop(columns=["Var_N1", "Var_N2", "Area_N2"])


def build_features(
    units: pd.DataFrame, raw: Raw, labels: pd.DataFrame, cutoff_cfg: dict, parc_units: pd.DataFrame, min_area: float = 0.05
) -> pd.DataFrame:
    """Return the full feature frame for ``units`` (any campaigns), honouring the cutoff."""
    from .data import attach_parcellaire

    u = attach_parcellaire(units, parc_units)
    area = u["Area_start"].where(u["Area_start"] >= min_area, u["Area_end"].where(u["Area_end"] >= min_area))
    u["Area_ha"] = area
    u["Area_missing"] = u["Area_ha"].isna().astype(int)
    u["Age"] = (u["Campagne"].map(campaign_end_year) - u["Plant_year"]).clip(0, 100)

    irr, npk, _ = clean_inputs(raw)
    cut = _agg_cut(irr, npk, cutoff_cfg)
    u = u.merge(cut, on=KEY, how="left", validate="one_to_one")
    season = _agg_season(irr, npk)
    season["Campagne"] = season["Campagne"].map(
        lambda c: f"{(campaign_start_year(c) + 1) % 100:02d}/{(campaign_start_year(c) + 2) % 100:02d}"
    )
    season = season.rename(columns={"Irr_season_m3": "Irr_prev_m3", "NPK_season": "NPK_prev"})
    u = u.merge(season, on=KEY, how="left", validate="one_to_one")
    # no record at all -> NaN with a flag; a recorded zero stays a zero
    u["Inputs_cut_missing"] = (u["Irr_cut_records"].isna() & u["NPK_cut_records"].isna()).astype(int)
    a = u["Area_ha"]
    u["Irr_cut_per_ha"] = u["Irr_cut_m3"] / a
    u["NPK_cut_per_ha"] = (u["N_cut"] + u["P_cut"] + u["K_cut"]) / a
    u["Irr_prev_per_ha"] = u["Irr_prev_m3"] / a
    u["NPK_prev_per_ha"] = u["NPK_prev"] / a

    h = history_features(u, labels)
    u = u.merge(h, on="unit_id", how="left", validate="one_to_one")
    return u


def labels_table(units_feat_or_units: pd.DataFrame, parc_units: pd.DataFrame, min_area: float = 0.05) -> pd.DataFrame:
    """Completed-campaign labels with area and variety, for history lookups."""
    from .data import attach_parcellaire

    u = attach_parcellaire(units_feat_or_units, parc_units)
    u["Area_ha"] = u["Area_start"].where(u["Area_start"] >= min_area, u["Area_end"].where(u["Area_end"] >= min_area))
    return u[["Campagne", "Num Parcelle", "Libelle Site", "Libelle Variete", "Tonnage_kg", "Area_ha"]]
