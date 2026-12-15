"""Model fitting. CatBoost (native categoricals, NaN-aware) is the main candidate.

``target_mode``: "kg" (raw), "log" (log1p), "kgha" (kg per hectare, predictions are multiplied by area).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .features import CAT_COLS, FEATURE_SETS

DEFAULT_PARAMS = dict(iterations=600, learning_rate=0.04, depth=5, l2_leaf_reg=5.0, loss_function="RMSE", one_hot_max_size=255)


@dataclass
class FittedModel:
    family: str  # "catboost" | "random_forest"
    estimator: object
    feature_cols: list[str]
    cat_cols: list[str]
    target_mode: str
    fill_values: dict = field(default_factory=dict)  # random forest only: medians learned on train
    cat_levels: dict = field(default_factory=dict)  # random forest only
    params: dict = field(default_factory=dict)
    seed: int = 42

    # ---- prediction -------------------------------------------------------------
    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].copy()
        if self.family == "catboost":
            for c in self.cat_cols:
                X[c] = X[c].fillna("NA").astype(str)
            return X
        for c in self.cat_cols:  # random forest: ordinal codes, unseen -> -1
            X[c] = X[c].map(self.cat_levels[c]).fillna(-1)
        for c, v in self.fill_values.items():
            X[c] = X[c].fillna(v)
        return X

    def predict_kg(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict(self._matrix(df))
        if self.target_mode == "log":
            p = np.expm1(raw)
        elif self.target_mode == "kgha":
            p = raw * df["Area_ha"].to_numpy()
        else:
            p = raw
        return np.clip(p, 0, None)


def _target(df: pd.DataFrame, mode: str) -> np.ndarray:
    y = df["Tonnage_kg"].to_numpy()
    if mode == "log":
        return np.log1p(y)
    if mode == "kgha":
        return y / df["Area_ha"].to_numpy()
    return y


def fit_model(
    train: pd.DataFrame,
    feature_set: str = "M2",
    target_mode: str = "kg",
    family: str = "catboost",
    seed: int = 42,
    params: dict | None = None,
) -> FittedModel:
    cols = FEATURE_SETS[feature_set]
    cats = [c for c in cols if c in CAT_COLS]
    tr = train.dropna(subset=["Tonnage_kg"])
    if target_mode == "kgha":
        tr = tr[tr["Area_ha"] > 0]
    p = {**DEFAULT_PARAMS, **(params or {})}
    if family == "catboost":
        est = CatBoostRegressor(**p, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=4, cat_features=cats)
        fm = FittedModel(family, est, cols, cats, target_mode, params=p, seed=seed)
        est.fit(fm._matrix(tr), _target(tr, target_mode))
        return fm
    from sklearn.ensemble import RandomForestRegressor

    levels = {c: {v: i for i, v in enumerate(sorted(tr[c].dropna().astype(str).unique()))} for c in cats}
    tr = tr.copy()
    for c in cats:
        tr[c] = tr[c].astype(str)
    nums = [c for c in cols if c not in cats]
    fills = {c: float(tr[c].median()) if tr[c].notna().any() else 0.0 for c in nums}
    est = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5, random_state=seed, n_jobs=4)
    fm = FittedModel(family, est, cols, cats, target_mode, fills, levels, params={"n_estimators": 500}, seed=seed)
    est.fit(fm._matrix(tr), _target(tr, target_mode))
    return fm


def predict_units(fm: FittedModel, units: pd.DataFrame) -> pd.DataFrame:
    """Predictions + ``ok`` flag. kg/ha models need an area; other units are flagged for fallback."""
    p = fm.predict_kg(units.assign(Area_ha=units["Area_ha"].fillna(0))) if fm.target_mode == "kgha" else fm.predict_kg(units)
    ok = np.ones(len(units), dtype=bool)
    if fm.target_mode == "kgha":
        ok = (units["Area_ha"].fillna(0) > 0).to_numpy()
    return pd.DataFrame({"pred_kg": p, "ok": ok}, index=units.index)
