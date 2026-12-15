"""Schema validation, data loading, synthetic edge cases."""

from __future__ import annotations

import pandas as pd
import pytest

from citrus import synthetic, validation
from citrus.config import load_config
from citrus.data import build_units, load_raw, parcellaire_by_unit
from citrus.validation import DataError, check_columns, data_quality_report


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory):
    return synthetic.generate(tmp_path_factory.mktemp("sample"), n_sites=3, parcels_per_site=5)


def test_load_raw_on_synthetic_data_and_types(sample_dir):
    raw = load_raw(sample_dir)
    assert raw.train["Num Parcelle"].dtype == object or str(raw.train["Num Parcelle"].dtype).startswith("str")
    assert {"Eau_m3"} <= set(raw.irrigation.columns)  # accented column normalised
    assert raw.irrigation["Date"].notna().all()


def test_missing_file_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing input files"):
        load_raw(tmp_path)


def test_invalid_schema_names_the_missing_column(sample_dir, tmp_path):
    for f in sample_dir.glob("*.csv"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    df = pd.read_csv(tmp_path / "Parcellaire.csv").drop(columns=["Sup Debut Camp"])
    df.to_csv(tmp_path / "Parcellaire.csv", index=False)
    with pytest.raises(DataError, match="Sup Debut Camp"):
        load_raw(tmp_path)


def test_check_columns_wildcard():
    check_columns(pd.DataFrame(columns=["a", "Qté eau (m3)"]), ["a", "Qt* eau (m3)"], "irr")
    with pytest.raises(DataError):
        check_columns(pd.DataFrame(columns=["a"]), ["a", "Qt* eau (m3)"], "irr")


def test_quality_report_flags_known_synthetic_edge_cases(sample_dir):
    cfg = load_config("configs/demo.yaml")
    raw = load_raw(sample_dir)
    rep = data_quality_report(raw, build_units(raw), parcellaire_by_unit(raw.parcellaire), cfg)
    assert rep["status"] == "PASSED_WITH_WARNINGS" and rep["synthetic"] is True
    assert rep["counts"]["irrigation_outliers"] == 1 and rep["counts"]["negative_n_values"] == 1
    assert rep["counts"]["parcellaire_rows_with_duplicate_key"] >= 2


def test_report_fails_when_configured_campaign_is_missing(sample_dir):
    cfg = load_config("configs/demo.yaml")
    cfg["campaigns"] = {"labelled": ["20/21", "21/22", "22/23", "23/24", "99/00"], "forecast": "24/25"}
    raw = load_raw(sample_dir)
    rep = data_quality_report(raw, build_units(raw), parcellaire_by_unit(raw.parcellaire), cfg)
    assert rep["status"] == "FAILED" and rep["errors"]


def test_validate_cli_returns_1_with_message_on_bad_data_dir(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CITRUS_DATA_DIR", str(tmp_path))
    assert validation.main(["--config", "configs/demo.yaml"]) == 1
    assert "Validation failed" in caplog.text
