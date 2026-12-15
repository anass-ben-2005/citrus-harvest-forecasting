from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citrus.baselines import YieldTable
from citrus.config import load_config
from citrus.features import labels_table
from citrus.models import fit_model
from citrus.predict import Forecaster, features_from_upload, load_forecaster, make_forecast, prepare_upload, save_forecaster, site_summary
from citrus.validation import DataError


def _forecaster(ws, with_model=False):
    camps = ["20/21", "21/22", "22/23"]
    feats = ws.features(camps, camps)
    fm = fit_model(feats, "M1", "kgha", params={"iterations": 30}) if with_model else None
    hist = labels_table(ws.units[ws.units.Campagne.isin(camps)], ws.parc_units, 0.05)
    return Forecaster("test-v1", "model" if with_model else "B1", YieldTable(feats), fm, tuple(camps)), hist


def _upload(rows):
    return pd.DataFrame(rows, columns=["Campagne", "Libelle Site", "Num Parcelle", "Libelle Variete", "Area_ha"])


def test_acceptance_gap_and_incomplete_total(ws):
    """Site forecast 120 t vs booked 105 t -> gap 15 t; removing a required area marks the total incomplete."""
    fdf = pd.DataFrame(
        {
            "unit_id": ["a", "b"],
            "Libelle Site": ["S", "S"],
            "predicted_kg": [70_000.0, 50_000.0],
            "reference_kg": [60_000.0, 50_000.0],
            "review_status": ["ok", "ok"],
            "site_total_complete": [True, True],
        }
    )
    s = site_summary(fdf, {"S": 105.0})
    assert s.loc[0, "forecast_t"] == pytest.approx(120.0) and s.loc[0, "gap_t"] == pytest.approx(15.0)
    fc, hist = _forecaster(ws)
    cfg = load_config()
    up = _upload([("23/24", "Site A", "100", "V1", 5.0), ("23/24", "Site A", "101", "V1", np.nan)])
    clean, issues = prepare_upload(up)
    assert len(issues) == 1 and issues.iloc[0]["unit"] == "Site A/101"
    out = make_forecast(features_from_upload(clean, hist, cfg), fc, cfg)
    assert not out["site_total_complete"].any()  # whole site flagged incomplete
    fixed = up.assign(Area_ha=[5.0, 8.0])
    clean2, issues2 = prepare_upload(fixed)
    out2 = make_forecast(features_from_upload(clean2, hist, cfg), fc, cfg)
    assert issues2.empty and out2["site_total_complete"].all()
    assert np.isfinite(out2["predicted_kg"]).all()


def test_ambiguous_duplicate_upload_is_blocked():
    with pytest.raises(DataError):
        prepare_upload(_upload([("23/24", "Site A", "100", "V1", 5.0), ("23/24", "Site A", "100", "V1", 6.0)]))


def test_unseen_variety_and_missing_history_are_flagged(ws):
    fc, hist = _forecaster(ws)
    cfg = load_config()
    up = _upload([("23/24", "Site A", "100", "V_NEW", 5.0), ("23/24", "Site B", "999", "V1", 3.0)])
    clean, _ = prepare_upload(up)
    out = make_forecast(features_from_upload(clean, hist, cfg), fc, cfg)
    assert (out["review_status"] == "needs_review").all()
    assert out["review_reason"].str.contains("not seen").iloc[0] and out["review_reason"].str.contains("no previous").iloc[1]


def test_history_for_upload_ignores_later_campaigns(ws):
    fc, hist = _forecaster(ws)
    cfg = load_config()
    clean, _ = prepare_upload(_upload([("21/22", "Site A", "100", "V1", 5.0)]))
    f = features_from_upload(clean, hist, cfg)  # snapshot contains 21/22 and 22/23 labels, only 20/21 may be used
    prev = hist[(hist["Num Parcelle"] == "100") & (hist.Campagne == "20/21")]["Tonnage_kg"].iloc[0]
    assert f["Prod_N1"].iloc[0] == pytest.approx(prev)


@pytest.mark.parametrize("with_model", [False, True])
def test_bundle_reload_gives_identical_forecast(ws, tmp_path, with_model):
    fc, hist = _forecaster(ws, with_model)
    save_forecaster(fc, tmp_path / "b", hist)
    fc2, hist2, meta = load_forecaster(tmp_path / "b")
    f = ws.features(["23/24"], ["20/21", "21/22", "22/23"])
    np.testing.assert_allclose(fc.predict(f)["pred_kg"], fc2.predict(f)["pred_kg"])
    assert meta["version"] == "test-v1" and "Area_ha" in meta["expected_input_columns"]


def test_units_are_kg_and_display_is_tonnes(ws):
    fc, hist = _forecaster(ws)
    cfg = load_config()
    out = make_forecast(ws.features(["23/24"], ["22/23"]), fc, cfg)
    assert cfg["units"]["display_divisor"] == 1000
    assert out["predicted_kg"].between(1_000, 5_000_000).all()  # kg scale, not tonnes
