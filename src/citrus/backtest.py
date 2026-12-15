"""Chronological campaign replays, model comparison, frozen model decision and MLflow logging.

Library: ``Workspace`` (inputs + units) and ``replay`` (train on earlier campaigns, forecast a later one).
CLI:     ``python -m citrus.backtest --config configs/default.yaml``

No shuffled splits. Features of the evaluated campaign are built from raw inputs, the cutoff rule
and the labels of the TRAIN campaigns only; the evaluated campaign's own labels are used solely for scoring.
The model decision uses the DEVELOPMENT campaigns only; the audit campaign is logged but never used to choose.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate
from .baselines import YieldTable, benchmark_b0, benchmark_b1
from .config import DEFAULT_CONFIG, ensure_dir, git_commit, load_config, replay_plan, setup_logging
from .data import build_units, input_manifest, load_raw, parcellaire_by_unit
from .features import FEATURE_SETS, build_features, labels_table
from .models import FittedModel, fit_model, predict_units

log = logging.getLogger("citrus.backtest")


@dataclass
class Workspace:
    """Everything a replay needs: config, raw tables, the units table and per-unit parcel attributes."""

    cfg: dict
    raw: object
    units: pd.DataFrame
    parc_units: pd.DataFrame

    @classmethod
    def open(cls, cfg: dict | str | Path | None = None) -> Workspace:
        cfg = cfg if isinstance(cfg, dict) else load_config(cfg)
        raw = load_raw(cfg["data_dir"])
        return cls(cfg, raw, build_units(raw), parcellaire_by_unit(raw.parcellaire))

    @property
    def min_area(self) -> float:
        return self.cfg["fallback"]["min_area_ha"]

    def features(self, campaigns: list[str], label_campaigns: list[str]) -> pd.DataFrame:
        """Features for ``campaigns`` using labels only from ``label_campaigns``."""
        known = self.units[self.units["Campagne"].isin(label_campaigns) & (self.units["split"] == "train")]
        labels = labels_table(known, self.parc_units, self.min_area)
        u = self.units[self.units["Campagne"].isin(campaigns)].copy()
        return build_features(u, self.raw, labels, self.cfg["cutoff"], self.parc_units, self.min_area)


@dataclass
class MethodSpec:
    name: str
    kind: str  # "b0" | "b1" | "model"
    feature_set: str = "M2"
    target_mode: str = "kg"
    family: str = "catboost"
    seed: int = 42
    params: dict | None = None


def replay(
    ws: Workspace, train_campaigns: list[str], val_campaign: str, methods: list[MethodSpec], keep_models: bool = False
) -> tuple[pd.DataFrame, dict[str, FittedModel]]:
    """One prediction per unit per method, plus the fitted models if requested."""
    feats = ws.features(train_campaigns + [val_campaign], train_campaigns)
    tr = feats[feats["Campagne"].isin(train_campaigns)]
    va = feats[feats["Campagne"] == val_campaign].copy()
    table = YieldTable(tr)
    out = va[["unit_id", "Campagne", "Libelle Site", "Num Parcelle", "Libelle Variete", "Area_ha", "Tonnage_kg", "Prod_N1"]].copy()
    models: dict[str, FittedModel] = {}
    for m in methods:
        if m.kind == "b0":
            r = benchmark_b0(va, table, *ws.cfg["fallback"]["area_ratio_tolerance"])
        elif m.kind == "b1":
            r = benchmark_b1(va, table)
        else:
            fm = fit_model(tr, m.feature_set, m.target_mode, m.family, m.seed, m.params)
            r = predict_units(fm, va)
            if (~r["ok"]).any():  # kg/ha model without an area -> fall back to B1, flagged
                r.loc[~r["ok"], "pred_kg"] = benchmark_b1(va, table).loc[~r["ok"], "pred_kg"]
            if keep_models:
                models[m.name] = fm
        out[m.name] = r["pred_kg"].to_numpy()
        out[m.name + "_ok"] = r["ok"].to_numpy()
    return out, models


def score(preds: pd.DataFrame, methods: list[MethodSpec]) -> pd.DataFrame:
    return pd.DataFrame([{"method": m.name, **evaluate.summarise(preds, m.name, m.name + "_ok")} for m in methods])


def candidate_methods(seed: int) -> tuple[list[MethodSpec], list[MethodSpec]]:
    """Planned candidates B0, B1, M1-M3 (raw kg) and the variants from which M4 / M5 are derived."""
    base = [MethodSpec("B0", "b0"), MethodSpec("B1", "b1")] + [MethodSpec(f"M{k}", "model", f"M{k}", "kg", seed=seed) for k in (1, 2, 3)]
    variants = [MethodSpec(f"M{k}_kgha", "model", f"M{k}", "kgha", seed=seed) for k in (1, 2, 3)]
    variants += [MethodSpec(f"RF_M{k}_kgha", "model", f"M{k}", "kgha", "random_forest", seed) for k in (1, 2, 3)]
    variants += [MethodSpec(f"M{k}_log", "model", f"M{k}", "log", seed=seed) for k in (1, 2, 3)]  # sensitivity only
    return base, variants


def select_champion(results: dict[str, pd.DataFrame], dev: list[str], specs: list[MethodSpec]) -> dict:
    """Frozen rule: a model must beat the stronger benchmark on EVERY development campaign at >= coverage."""
    tab = pd.DataFrame({c: results[c]["site_mae_t"] for c in dev})
    tab["mean"] = tab.mean(axis=1)
    cov = pd.DataFrame({c: results[c]["unit_coverage"] for c in dev}).min(axis=1)
    strong = tab.loc[["B0", "B1"], "mean"].idxmin()
    passing = [
        m.name
        for m in specs
        if m.kind == "model"
        and m.name in tab.index
        and all(tab.loc[m.name, c] < tab.loc[strong, c] for c in dev)
        and cov[m.name] >= cov[strong]
    ]
    champion = tab.loc[passing, "mean"].idxmin() if passing else strong
    return {
        "stronger_benchmark": strong,
        "models_passing_all_dev_campaigns": passing,
        "champion": champion,
        "rule": "a model must have lower site MAE than the stronger benchmark on EVERY development campaign at >= coverage; "
        "otherwise ship the benchmark and keep the model as experimental",
    }


def _site_chart(p: pd.DataFrame, name: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = evaluate.site_table(p, name)
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, t["actual_kg"] / 1000, 0.4, label="actual (t)", color="#9aa5b1")
    ax.bar(x + 0.2, t["pred_kg"] / 1000, 0.4, label=f"{name} forecast (t)", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(t["Libelle Site"], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("tonnes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_backtest(cfg: dict, ws: Workspace | None = None) -> dict:
    """Replay all campaigns, choose the champion on development data, log everything, write reports."""
    import mlflow

    from . import tracking

    ws = ws or Workspace.open(cfg)
    out_dir = ensure_dir(cfg["output_dir"])
    seed = cfg["model"]["seed"]
    manifest = input_manifest(cfg["data_dir"], cfg["cutoff"])
    (out_dir / "input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dhash = manifest["manifest_hash"][:10]
    plan = replay_plan(cfg)
    dev = [v for _, v, role in plan if role == "development"]
    audit = [v for _, v, role in plan if role == "audit"]

    base, variants = candidate_methods(seed)
    results: dict[str, pd.DataFrame] = {}
    preds: dict[str, pd.DataFrame] = {}
    for train_c, val_c, role in plan:
        log.info("replay: train %s -> evaluate %s (%s)", train_c, val_c, role)
        p, _ = replay(ws, train_c, val_c, base + variants)
        preds[val_c], results[val_c] = p, score(p, base + variants).set_index("method")

    # M4 = the planned "kg/ha x area" change applied to the strongest of M1-M3 on development campaigns only.
    dev_mean = pd.DataFrame({c: results[c]["site_mae_t"] for c in dev}).mean(axis=1)
    best = dev_mean[["M1", "M2", "M3"]].idxmin()
    alias = {"M4": f"{best}_kgha", "M5": f"RF_{best}_kgha"}
    specs = {m.name: m for m in base + variants}
    cands = base + [MethodSpec(**{**specs[v].__dict__, "name": k}) for k, v in alias.items()]
    for c in results:
        for k, v in alias.items():
            results[c].loc[k] = results[c].loc[v]
            preds[c][k], preds[c][k + "_ok"] = preds[c][v], preds[c][v + "_ok"]
    names = [m.name for m in cands]
    decision = select_champion(results, dev, cands)
    decision.update(
        {
            "m4_base_feature_set": best,
            "candidate": cfg["model"]["candidate"],
            "candidate_spec": {"feature_set": specs[alias["M4"]].feature_set, "target_mode": "kgha", "family": "catboost"},
            "development_campaigns": dev,
            "audit_campaigns": audit,
            "dataset_hash": dhash,
            "config_hash": cfg["_config_hash"],
            "cutoff": cfg["cutoff"],
            "note": "Audit campaigns were used during notebook development: they are a retrospective audit, not an untouched test set.",
        }
    )
    log.info("decision: %s", json.dumps({k: decision[k] for k in ("stronger_benchmark", "models_passing_all_dev_campaigns", "champion")}))

    # ---- reports
    comp = evaluate.comparison_table(results, dev, names + [v.name for v in variants])
    comp.to_csv(out_dir / "model_comparison.csv", index=False)
    metrics_json = {c: results[c].round(3).reset_index().to_dict("records") for c in results}
    (out_dir / "evaluation_metrics.json").write_text(
        json.dumps({"synthetic": cfg.get("synthetic", False), "results": metrics_json}, indent=2, default=float), encoding="utf-8"
    )
    (out_dir / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    pd.concat(
        [
            p[
                [
                    "unit_id",
                    "Campagne",
                    "Libelle Site",
                    "Num Parcelle",
                    "Libelle Variete",
                    "Area_ha",
                    "Tonnage_kg",
                    "Prod_N1",
                    *names,
                    *[n + "_ok" for n in names],
                ]
            ]
            for p in preds.values()
        ]
    ).to_csv(out_dir / "backtest_predictions.csv", index=False)
    ea = evaluate.error_analysis_md({c: preds[c] for c in preds}, decision["champion"], cfg["model"]["candidate"])
    if cfg.get("synthetic"):
        ea = "> SYNTHETIC DATA: these numbers are not real results.\n\n" + ea
    (out_dir / "error_analysis.md").write_text(ea, encoding="utf-8")
    (out_dir / "model_comparison.md").write_text(evaluate.md_table(comp), encoding="utf-8")

    # ---- MLflow: parent run per candidate, child run per replay
    tracking.setup(cfg["mlflow_dir"])
    commit = git_commit()
    questions = {
        "B0": "last-known-production rule",
        "B1": "site x variety yield",
        "M1": "stable parcel info",
        "M2": "+ previous production history",
        "M3": "+ irrigation/fertilizer by cutoff",
        "M4": "kg/ha x area",
        "M5": "random forest comparison",
    }
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for m in cands:
            with mlflow.start_run(run_name=m.name):
                mlflow.set_tags(
                    {
                        "candidate": m.name,
                        "git_commit": commit,
                        "question": questions[m.name],
                        "synthetic": str(cfg.get("synthetic", False)),
                    }
                )
                mlflow.log_params(
                    {
                        "model_name": m.name,
                        "kind": m.kind,
                        "family": m.family,
                        "feature_set": m.feature_set if m.kind == "model" else "-",
                        "target_mode": m.target_mode if m.kind == "model" else "-",
                        "seed": m.seed,
                        "model_params": json.dumps(m.params or {}),
                        "cutoff": f"{cfg['cutoff']['month']:02d}-{cfg['cutoff']['day']:02d}",
                        "prediction_unit": "parcel x site x campaign (kg)",
                        "dataset_hash": dhash,
                        "config_hash": cfg["_config_hash"],
                        "missing_data_rule": "NaN + flags (CatBoost native); RF: train median",
                        "correction": "none",
                    }
                )
                mlflow.log_dict({k: FEATURE_SETS[k] for k in FEATURE_SETS}, "feature_definitions.json")
                for key in ("site_mae_t", "parcel_mae_kg", "signed_site_error_t"):
                    mlflow.log_metric(f"dev_mean_{key}", float(np.mean([results[c].loc[m.name, key] for c in dev])))
                mlflow.log_metric(
                    "dev_mean_site_mae_diff_vs_B1_t",
                    float(np.mean([results[c].loc[m.name, "site_mae_t"] - results[c].loc["B1", "site_mae_t"] for c in dev])),
                )
                for train_c, val_c, role in plan:
                    with mlflow.start_run(run_name=f"{m.name}@{val_c}", nested=True):
                        mlflow.set_tags({"evaluation_campaign": val_c, "role": role, "training_campaigns": ",".join(train_c)})
                        r = results[val_c].loc[m.name]
                        mlflow.log_metrics(
                            {
                                "site_mae_t": r.site_mae_t,
                                "signed_site_error_t": r.signed_site_error_t,
                                "parcel_mae_kg": r.parcel_mae_kg,
                                "total_error_pct": r.total_error_pct,
                                "unit_coverage": r.unit_coverage,
                                "area_coverage": r.area_coverage,
                                "site_mae_diff_vs_B1_t": r.site_mae_t - results[val_c].loc["B1", "site_mae_t"],
                            }
                        )
                        p = preds[val_c]
                        _site_chart(p, m.name, tmp / "site_comparison.png")
                        mlflow.log_artifact(str(tmp / "site_comparison.png"))
                        sub = (
                            p.assign(err=p[m.name] - p["Tonnage_kg"])
                            .groupby("Libelle Variete")
                            .agg(n=("err", "size"), mae_kg=("err", lambda s: s.abs().mean()), bias_kg=("err", "mean"))
                        )
                        sub.to_csv(tmp / "errors_by_variety.csv")
                        mlflow.log_artifact(str(tmp / "errors_by_variety.csv"))
                        mlflow.log_dict(
                            {"units_expected": int(len(p)), "units_fallback": p.loc[~p[m.name + "_ok"], "unit_id"].tolist()},
                            "exclusions.json",
                        )
        with mlflow.start_run(run_name="backtest-summary"):
            mlflow.set_tags({"git_commit": commit, "champion": decision["champion"]})
            mlflow.log_params({"dataset_hash": dhash, "config_hash": cfg["_config_hash"]})
            for f in ("model_comparison.csv", "evaluation_metrics.json", "decision.json", "error_analysis.md", "input_manifest.json"):
                mlflow.log_artifact(str(out_dir / f))
    return {"decision": decision, "results": results, "preds": preds, "comparison": comp}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m citrus.backtest", description="Chronological backtest, model comparison and MLflow logging"
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    try:
        res = run_backtest(cfg)
    except (FileNotFoundError, ValueError) as e:
        log.error("Backtest failed: %s", e)
        return 1
    print(evaluate.md_table(res["comparison"]))
    print("champion:", res["decision"]["champion"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
