"""Decision metrics and report tables. Everything is computed in kg; divide by 1000 only for display."""

from __future__ import annotations

import numpy as np
import pandas as pd


def site_table(df: pd.DataFrame, pred_col: str, true_col: str = "Tonnage_kg") -> pd.DataFrame:
    """Per-site forecast, actual, signed error (pred - actual; negative = capacity shortage)."""
    g = df.groupby("Libelle Site").agg(pred_kg=(pred_col, "sum"), actual_kg=(true_col, "sum"), n_units=(pred_col, "size"))
    g["signed_error_kg"] = g["pred_kg"] - g["actual_kg"]
    g["abs_error_kg"] = g["signed_error_kg"].abs()
    return g.reset_index()


def site_mae_kg(df: pd.DataFrame, pred_col: str, true_col: str = "Tonnage_kg") -> float:
    """Primary metric: mean over sites of |sum of parcel forecasts - actual site total|."""
    return float(site_table(df, pred_col, true_col)["abs_error_kg"].mean())


def signed_site_error_kg(df: pd.DataFrame, pred_col: str, true_col: str = "Tonnage_kg") -> float:
    return float(site_table(df, pred_col, true_col)["signed_error_kg"].mean())


def parcel_mae_kg(df: pd.DataFrame, pred_col: str, true_col: str = "Tonnage_kg") -> float:
    return float((df[pred_col] - df[true_col]).abs().mean())


def coverage(df: pd.DataFrame, ok_col: str, area_col: str = "Area_ha") -> dict:
    """Share of expected units forecast by the intended method (not a fallback), and area share."""
    ok = df[ok_col].astype(bool)
    a = df[area_col].fillna(0)
    return {"unit_coverage": float(ok.mean()), "area_coverage": float(a[ok].sum() / a.sum()) if a.sum() > 0 else float("nan")}


def planning_cost(df: pd.DataFrame, pred_col: str, shortage_rate: float, surplus_rate: float, true_col: str = "Tonnage_kg") -> float:
    """Cost once prices exist: shortage tonnes x shortage rate + surplus tonnes x unused-capacity rate."""
    t = site_table(df, pred_col, true_col)
    short = (-t["signed_error_kg"]).clip(lower=0) / 1000
    surplus = t["signed_error_kg"].clip(lower=0) / 1000
    return float((short * shortage_rate + surplus * surplus_rate).sum())


def summarise(df: pd.DataFrame, pred_col: str, ok_col: str) -> dict:
    return {
        "site_mae_t": site_mae_kg(df, pred_col) / 1000,
        "signed_site_error_t": signed_site_error_kg(df, pred_col) / 1000,
        "parcel_mae_kg": parcel_mae_kg(df, pred_col),
        "total_error_pct": float((df[pred_col].sum() - df["Tonnage_kg"].sum()) / df["Tonnage_kg"].sum() * 100),
        **coverage(df, ok_col),
    }


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no extra dependency)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


def comparison_table(results: dict[str, pd.DataFrame], dev: list[str], methods: list[str]) -> pd.DataFrame:
    """Site MAE (tonnes) per method and campaign, plus the development mean."""
    rows = []
    for m in methods:
        row = {"method": m, **{f"site_mae_{c}_t": round(float(results[c].loc[m, "site_mae_t"]), 1) for c in results}}
        row["dev_mean_t"] = round(float(np.mean([results[c].loc[m, "site_mae_t"] for c in dev])), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def error_analysis_md(preds: dict[str, pd.DataFrame], champion: str, candidate: str, baseline: str = "B0") -> str:
    """Markdown error analysis: season-wide level, bias-correction test, largest site and parcel misses."""
    camps = list(preds)
    out = [
        "# Error analysis\n",
        "## Season-wide level: actual total / forecast total\n",
        "If this ratio swings strongly between seasons, the error is a whole-season shift, not a parcel problem.\n",
    ]
    rows = [
        {
            "campaign": c,
            "actual_kt": round(p.Tonnage_kg.sum() / 1e6, 1),
            **{f"actual/{m}": round(p.Tonnage_kg.sum() / p[m].sum(), 2) for m in (baseline, champion, candidate)},
        }
        for c, p in preds.items()
    ]
    out.append(md_table(pd.DataFrame(rows)) + "\n")
    out.append("## Bias-correction test (multiplier fitted on one season, applied to the next)\n")
    rows = []
    for fit_c, ap_c in zip(camps[:-1], camps[1:]):
        r = preds[fit_c].Tonnage_kg.sum() / preds[fit_c][champion].sum()
        p = preds[ap_c]
        rows.append(
            {
                "fit on": fit_c,
                "apply to": ap_c,
                "multiplier": round(r, 2),
                "site MAE uncorrected (t)": round(site_mae_kg(p, champion) / 1e3),
                "site MAE corrected (t)": round(site_mae_kg(p.assign(c=p[champion] * r), "c") / 1e3),
            }
        )
    out.append(
        md_table(pd.DataFrame(rows)) + "\n\nA fixed multiplier is only justified if the sign of the bias is stable across seasons.\n"
    )
    for c in camps[1:]:
        p = preds[c]
        s = site_table(p, champion).set_index("Libelle Site")[["actual_kg", "signed_error_kg"]]
        s[f"{baseline}_err"] = site_table(p, baseline).set_index("Libelle Site")["signed_error_kg"]
        s[f"{candidate}_err"] = site_table(p, candidate).set_index("Libelle Site")["signed_error_kg"]
        s = (s / 1000).round(0)
        top = s.reindex(s["signed_error_kg"].abs().sort_values(ascending=False).index).head(5).reset_index()
        top.columns = ["site", "actual_t", f"{champion}_err_t", f"{baseline}_err_t", f"{candidate}_err_t"]
        wins = int((s[f"{baseline}_err"].abs() < s["signed_error_kg"].abs()).sum())
        out.append(
            f"## Five largest site misses of {champion}, {c}\n{md_table(top)}\n\n{baseline} beats {champion} on {wins} of {len(s)} sites.\n"
        )
    last = preds[camps[-1]].assign(err=lambda d: d[champion] - d.Tonnage_kg, base_err=lambda d: d[baseline] - d.Tonnage_kg)
    cols = ["unit_id", "Libelle Variete", "Area_ha", "Tonnage_kg", champion, baseline, "Prod_N1"]
    top = last.reindex(last.err.abs().sort_values(ascending=False).index).head(5)
    out.append(f"## Five largest parcel misses of {champion}, {camps[-1]} (kg)\n{md_table(top[cols].round(0))}\n")
    w = last[last.base_err.abs() < last.err.abs() * 0.5].sort_values("err", key=abs, ascending=False).head(1)
    if len(w):
        out.append(f"A case where the simple baseline {baseline} clearly wins (error < half):\n{md_table(w[cols].round(0))}\n")
    by = (
        last.groupby("Libelle Variete")
        .agg(n=("err", "size"), mae_kg=("err", lambda s: s.abs().mean()), bias_kg=("err", "mean"))
        .round(0)
        .sort_values("mae_kg", ascending=False)
        .head(6)
        .reset_index()
    )
    out.append(f"## Worst varieties by parcel MAE ({champion}, {camps[-1]})\n{md_table(by)}\n")
    return "\n".join(out)
