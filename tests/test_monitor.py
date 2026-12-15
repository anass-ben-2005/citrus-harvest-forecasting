from __future__ import annotations

import pandas as pd
import pytest

from citrus.monitor import forecast_time_flags, link_actuals, load_actuals, pre_forecast_checks
from citrus.validation import DataError


def _fc():
    return pd.DataFrame(
        {
            "unit_id": ["a", "b", "c"],
            "Libelle Site": ["S1", "S1", "S2"],
            "predicted_kg": [100.0, 200.0, 300.0],
            "reference_kg": [90.0, 250.0, 280.0],
            "planner_adjustment_kg": [None, -50.0, None],
            "review_reason": ["", "no previous-campaign history", "area missing/invalid: x"],
            "review_status": ["ok", "needs_review", "needs_review"],
        }
    )


def test_link_actuals_keeps_original_forecast_and_separates_planner(tmp_path):
    f = _fc()
    link = link_actuals(f, pd.Series({"a": 120.0, "b": 150.0, "c": 310.0})).set_index("Libelle Site")
    assert link.loc["S1", "model_err_kg"] == pytest.approx(30.0)  # (100+200) - (120+150)
    assert link.loc["S1", "planner_err_kg"] == pytest.approx(-20.0)  # adjustment -50 applied separately
    assert f["predicted_kg"].tolist() == [100.0, 200.0, 300.0]


def test_link_actuals_counts_units_without_actuals():
    link = link_actuals(_fc(), pd.Series({"a": 1.0}))
    assert link.attrs["units_without_actuals"] == 2


def test_forecast_flags_rates():
    fl = forecast_time_flags(_fc(), max_missing_history=0.2)
    assert fl["missing_history_rate"] == pytest.approx(1 / 3) and fl["alert_missing_history"] is True
    assert fl["missing_area_rate"] == pytest.approx(1 / 3)


def test_pre_forecast_checks_report_missing_files_and_bad_area(tmp_path):
    units = pd.DataFrame(
        {"Campagne": ["24/25"] * 2, "Num Parcelle": ["1", "2"], "Libelle Site": ["S", "S"], "Area_ha": [3.0, float("nan")]}
    )
    rep = pre_forecast_checks(tmp_path, units)
    assert {"missing file", "invalid area"} <= set(rep["check"])


def test_load_actuals_none_when_not_available(tmp_path):
    cfg = {"actuals_file": None}
    assert load_actuals(cfg, "24/25", None, None) is None
    with pytest.raises(FileNotFoundError):
        load_actuals(cfg, "24/25", tmp_path / "nope.csv")
    bad = tmp_path / "a.csv"
    pd.DataFrame({"Campagne": ["24/25"], "Libelle Site": ["S"], "Num Parcelle": ["1"]}).to_csv(bad, index=False)
    with pytest.raises(DataError):
        load_actuals(cfg, "24/25", bad)
