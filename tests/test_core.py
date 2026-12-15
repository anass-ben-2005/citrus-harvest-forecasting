"""Acceptance tests for joins, missing flags, future-data exclusion, label independence, units."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citrus import evaluate as metrics
from citrus.backtest import MethodSpec, replay
from citrus.data import KEY, build_units
from citrus.validation import DataError, validate_keys


# ---------------------------------------------------------------- joins / reconciliation
def test_units_reconcile_target_totals(raw):
    units = build_units(raw)
    by_c = raw.train.groupby("Campagne")["Tonnage (Kg)"].sum()
    assert units[units.split == "train"].groupby("Campagne")["Tonnage_kg"].sum().round(6).equals(by_c.round(6))
    assert units["unit_id"].is_unique


def test_duplicate_parcellaire_row_does_not_add_units(ws):
    """The duplicated Parcellaire record is aggregated; the join stays many_to_one."""
    feats = ws.features(["20/21", "21/22"], ["20/21"])
    assert len(feats) == len(ws.units[ws.units.Campagne.isin(["20/21", "21/22"])])
    row = feats[(feats["Num Parcelle"] == "101") & (feats.Campagne == "21/22")].iloc[0]
    assert row["Area_ha"] == pytest.approx(9.0)  # 8 + 1 ha, summed


def test_duplicate_key_is_blocked():
    df = pd.DataFrame({"Campagne": ["24/25"] * 2, "Num Parcelle": ["1", "1"], "Libelle Site": ["S", "S"]})
    with pytest.raises(DataError):
        validate_keys(df, KEY, "upload")


# ---------------------------------------------------------------- missing history
def test_missing_history_flags(ws):
    f = ws.features(["20/21", "21/22"], ["20/21"])
    first = f[f.Campagne == "20/21"]
    assert (first["Has_N1"] == 0).all() and first["Prod_N1"].isna().all()
    new_parcel = f[(f["Num Parcelle"] == "202") & (f.Campagne == "21/22")].iloc[0]
    assert new_parcel["Has_N1"] == 0 and np.isnan(new_parcel["Prod_N1"])


def test_history_values_match_previous_campaign(ws):
    f = ws.features(["20/21", "21/22"], ["20/21"])
    cur = f[(f["Num Parcelle"] == "100") & (f.Campagne == "21/22")].iloc[0]
    prev = ws.units[(ws.units["Num Parcelle"] == "100") & (ws.units.Campagne == "20/21")].iloc[0]
    assert cur["Prod_N1"] == pytest.approx(prev["Tonnage_kg"])
    assert cur["Has_N1"] == 1


# ---------------------------------------------------------------- future data exclusion
def _feat(ws, raw):
    from dataclasses import replace

    w = replace(ws, raw=raw)
    return w.features(["21/22"], ["20/21"]).set_index("unit_id")


def test_future_irrigation_record_changes_nothing_before_cutoff(ws, raw):
    base = _feat(ws, raw)
    r2 = type(raw)(raw.train, raw.test, raw.parcellaire, raw.irrigation.copy(), raw.npk.copy())
    late = (r2.irrigation["Campagne"] == "21/22") & (r2.irrigation["Date"] >= "2021-12-01")
    assert late.any()
    r2.irrigation.loc[late, "Eau_m3"] *= 1000  # tamper with FUTURE records only
    r2.npk.loc[(r2.npk["Campagne"] == "21/22") & (r2.npk["Date"] >= "2021-12-01"), "K"] *= 1000
    changed = _feat(ws, r2)
    cols = ["Irr_cut_m3", "Irr_cut_per_ha", "N_cut", "P_cut", "K_cut", "NPK_cut_per_ha"]
    pd.testing.assert_frame_equal(base[cols], changed[cols])


def test_record_before_cutoff_is_used(ws, raw):
    base = _feat(ws, raw)
    r2 = type(raw)(raw.train, raw.test, raw.parcellaire, raw.irrigation.copy(), raw.npk)
    early = (r2.irrigation["Campagne"] == "21/22") & (r2.irrigation["Date"] < "2021-12-01")
    r2.irrigation.loc[early, "Eau_m3"] *= 2
    changed = _feat(ws, r2)
    assert (changed["Irr_cut_m3"] > base["Irr_cut_m3"]).all()


def test_irrigation_vs_previous_season_only_uses_completed_campaign(ws, raw):
    f = ws.features(["21/22"], ["20/21"]).set_index("unit_id")
    full_prev = raw.irrigation[raw.irrigation.Campagne == "20/21"].groupby(["Num Parcelle"])["Eau_m3"].sum()
    got = f[f["Num Parcelle"] == "100"]["Irr_prev_m3"].iloc[0]
    assert got == pytest.approx(full_prev["100"])


# ---------------------------------------------------------------- held-out labels are never used
def test_validation_labels_do_not_change_features_or_predictions(ws):
    methods = [MethodSpec("B0", "b0"), MethodSpec("B1", "b1"), MethodSpec("M2", "model", "M2", "kg", params={"iterations": 40})]
    p1, _ = replay(ws, ["20/21", "21/22"], "22/23", methods)
    ws2 = type(ws)(ws.cfg, ws.raw, ws.units.copy(), ws.parc_units)
    m = ws2.units["Campagne"] == "22/23"
    ws2.units.loc[m, "Tonnage_kg"] = ws2.units.loc[m, "Tonnage_kg"] * 7 + 12345  # change held-out labels
    p2, _ = replay(ws2, ["20/21", "21/22"], "22/23", methods)
    for c in ["B0", "B1", "M2"]:
        np.testing.assert_allclose(p1[c], p2[c])
    assert not np.allclose(p1["Tonnage_kg"], p2["Tonnage_kg"])  # ... but scores change


# ---------------------------------------------------------------- unseen category, units, metrics
def test_unseen_variety_still_gets_finite_forecast(ws):
    u = ws.units.copy()
    u.loc[(u.Campagne == "22/23") & (u["Num Parcelle"] == "100"), "Libelle Variete"] = "V_NEW"
    w = type(ws)(ws.cfg, ws.raw, u, ws.parc_units)
    p, _ = replay(
        w, ["20/21", "21/22"], "22/23", [MethodSpec("B1", "b1"), MethodSpec("M1", "model", "M1", "kg", params={"iterations": 30})]
    )
    assert np.isfinite(p[["B1", "M1"]].to_numpy()).all()


def test_worked_example_site_error_and_units():
    df = pd.DataFrame({"Libelle Site": ["A", "B"], "pred": [120_000.0, 100_000.0], "Tonnage_kg": [140_000.0, 80_000.0]})
    t = metrics.site_table(df, "pred").set_index("Libelle Site")
    assert df["pred"].sum() == 220_000 == df["Tonnage_kg"].sum()  # company total exactly right
    assert t.loc["A", "signed_error_kg"] == -20_000  # shortage
    assert metrics.site_mae_kg(df, "pred") / 1000 == pytest.approx(20.0)  # tonnes
    assert metrics.planning_cost(df, "pred", shortage_rate=3.0, surplus_rate=1.0) == pytest.approx(20 * 3 + 20 * 1)


def test_missing_area_is_flagged_not_dropped(ws):
    u = ws.units.copy()
    pu = ws.parc_units[~((ws.parc_units["Num Parcelle"] == "100") & (ws.parc_units.Campagne == "22/23"))]
    w = type(ws)(ws.cfg, ws.raw, u, pu)
    p, _ = replay(w, ["20/21", "21/22"], "22/23", [MethodSpec("B1", "b1")])
    row = p[p["Num Parcelle"] == "100"].iloc[0]
    assert not row["B1_ok"] and np.isfinite(row["B1"])
    assert len(p) == (u.Campagne == "22/23").sum()
