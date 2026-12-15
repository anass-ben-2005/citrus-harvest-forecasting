# Citrus Harvest: seasonal forecast pipeline for packing-site capacity

[![CI](https://github.com/anass-ben-2005/citrus-harvest-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/anass-ben-2005/citrus-harvest-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![Tests](https://img.shields.io/badge/Tests-41%20passed-brightgreen)

A reproducible, command-line batch pipeline that forecasts the tonnes of citrus each packing site should prepare for a
campaign. It covers data validation, point-in-time feature engineering, chronological backtesting, experiment tracking
with MLflow, model registry and rollback, batch prediction with traceable exports, and lightweight monitoring.

Status: a reproducible, production-oriented reference implementation; it is **not** a deployed or production-proven system.
The reported results come from one anonymised agricultural data set with four labelled campaigns. The data is not distributed
with this repository: a synthetic sample with the same schema is included so every command can be run.

## Executive summary

- The task is a **seasonal** estimate per site, not a truck schedule.
- The chronological backtest shows that a **statistical baseline (B1: median yield per hectare by site and variety × area)
  beats every machine-learning candidate** under a pre-defined selection rule. B1 is the champion; a CatBoost model (M4)
  is registered as the *experimental* candidate.
- Errors are dominated by **season-wide swings** (actual / forecast total: 1.64, 0.78, 0.79), which none of the
  models and feature sets tested here managed to explain (this does not prove that no such signal exists). Site totals are therefore indicative: a typical site is off by roughly 300-650 t.
- The forecast for the final campaign (195 units) is **unscored**: no actuals exist. Sites with a parcel lacking area are flagged INCOMPLETE.

## Business problem and objective

A packing-site planner must reserve capacity before harvest. The question: *how many tonnes should each site prepare, and
where should the estimate be checked before booking?* The pipeline outputs forecast kg per parcel, aggregates to tonnes per
site, compares with the "same as last year" rule, and flags what needs human review. It does **not** know prices, so no
cost optimisation is claimed.

## Dataset and prediction granularity

| Item | Value |
|---|---|
| Source | Anonymised agricultural competition files: `train.csv`, `test.csv`, `Parcellaire.csv`, `Apports_N_P_K.csv`, `Irrigation_*.csv` (private; not redistributed) |
| Raw target rows | 1,629 monthly rows = parcel × harvest month |
| **Forecast unit** | **parcel × site × campaign, in kg** (794 labelled units over 20/21-23/24; 195 units to forecast for 24/25) |
| Campaigns | 20/21, 21/22, 22/23, 23/24 labelled; 24/25 to forecast |
| Site metric | absolute difference between the sum of parcel forecasts and the actual site total, averaged over sites, in tonnes |

Harvest months are never features (they are future information). A synthetic sample with the same schema is in `data/sample/`.

## Architecture

```mermaid
flowchart LR
    A[Raw CSVs / synthetic sample] --> V[validate<br/>schema + data quality]
    V --> B[backtest<br/>features, baselines, models, selection]
    B -->|decision.json| T[train<br/>fit all labelled campaigns]
    B --> M[(MLflow<br/>runs + metrics)]
    T --> R[(Model registry<br/>champion / candidate)]
    T --> S[models/ versioned bundles]
    S --> P[predict<br/>never retrains]
    A --> P
    P --> F[forecast CSV + summary + metadata]
    F --> O[monitor<br/>quality, drift, evaluation]
    X[actuals when available] --> O
```

## Data pipeline and feature engineering

`data.py` loads and type-normalises the files, aggregates monthly rows to units (and reconciles totals to the kg), and
aggregates Parcellaire to unit level (duplicate parcel rows from partial uprooting/replanting are summed; the join is
checked `many_to_one`). A naive join on parcel keys would grow the 1,629 monthly rows to 1,657: four units have duplicated
Parcellaire rows, multiplying 28 monthly rows (diagnosed by `scripts/audit_joins.py`).

`features.py` builds, for each unit: area (start of campaign, flagged if missing), tree age, categorical site / region /
variety / rootstock, history (production of the previous one and two campaigns, "last known" production, previous-year
yield, site yield last year, missing flags) and inputs (irrigation and fertilizer **before the cutoff**, plus the full
previous season). Missing values stay `NaN` with indicator flags; CatBoost handles them natively.

## Leakage prevention

| Risk | Control | Test |
|---|---|---|
| Future irrigation / fertilizer | records filtered to `Date < cutoff` **before** summing | `test_future_irrigation_record_changes_nothing_before_cutoff` |
| Same-campaign labels as history | history only from strictly earlier campaigns passed in explicitly | `test_validation_labels_do_not_change_features_or_predictions` |
| Full-dataset target encoding | none: native categoricals, no target-derived feature | n/a |
| Imputation from validation data | no imputation; fallbacks learned on training units only | `YieldTable` tests |
| In-sample forecasting | `predict` refuses a campaign the model was trained on | `test_prediction_for_a_trained_campaign_is_refused` |

## Temporal validation

| Train on | Evaluate | Role |
|---|---|---|
| 20/21 | 21/22 | development |
| 20/21-21/22 | 22/23 | development |
| 20/21-22/23 | 23/24 | **retrospective audit** (examined during earlier exploratory work, so *not* an untouched test set) |
| 20/21-23/24 | 24/25 | unscored forecast |

No shuffled cross-validation. The **1 December cutoff is a provisional assumption** (only 1-8 % of a season's tonnes are
harvested before it); confirm the real booking date with the planner (`configs/default.yaml: cutoff`).

## Baselines and ML experiments

| Id | Method |
|---|---|
| B0 | previous year: reuse the parcel's last production if its area is comparable (ratio 0.8-1.25), else global median yield × area |
| B1 | median kg/ha for the same site × variety (fallback: variety, then global) × current area |
| M1 | CatBoost on stable parcel information (area, age, site, region, variety, rootstock) |
| M2 | M1 + previous production history |
| M3 | M2 + irrigation and fertilizer available at the cutoff |
| M4 | CatBoost predicting kg/ha × area, on the strongest of M1-M3 (M1 features) |
| M5 | Random Forest, same setup as M4 |

## Results

Average site error in tonnes (lower is better), identical eligible units for every method:

| Model | 21/22 (dev) | 22/23 (dev) | Development mean | 23/24 (audit) |
|---|---|---|---|---|
| B0 previous year | 619 | 604 | 611 | 388 |
| **B1 historical yield (champion)** | 652 | **315** | **484** | **375** |
| M1 CatBoost | 651 | 410 | 530 | 430 |
| M2 CatBoost + history | 648 | 851 | 750 | 405 |
| M3 CatBoost + inputs | 694 | 817 | 756 | 433 |
| M4 CatBoost kg/ha | 625 | 347 | 486 | 435 |
| M5 Random Forest | 628 | 376 | 502 | 428 |

Full tables including signed errors, parcel MAE (kg) and coverage: `model_comparison.csv` and `evaluation_metrics.json`, written to `output_dir` by `python -m citrus.backtest`.

## Why B1 was selected

The pre-specified rule (applied to the development campaigns only; 23/24 never enters the choice, although its scores were seen in an early exploratory run): a model must beat the stronger baseline on **every** development campaign at equal
coverage. M4 wins on 21/22 (625 vs 652 t) but loses on 22/23 (347 vs 315 t); no model passes, so the baseline ships.
The reasons ML does not help here, with evidence in `error_analysis.md` (written by `python -m citrus.backtest`):

1. **Four seasons only.** 794 labelled units over four campaigns give a model very little evidence about what drives a season-wide shock.
2. **The error is a season effect.** The 21/22 harvest was almost twice the size of the 22/23 harvest. A bias multiplier is not reliable:
   the 21/22 multiplier (×1.64) tripled the 22/23 site error (315 → 929 t), whereas the 22/23 multiplier (×0.78) reduced the
   23/24 error (375 → 295 t). With one sign flip and only two tests, no correction is justified, and none is applied.
3. **History carries the previous shock.** M2 and M3 over-forecast the 22/23 total by about +107 % and +99 % because they inherit
   21/22's exceptional volume (B1: +28 %).
4. **B1 is a robust median.** Medians of kg/ha by site × variety are stable; flexible models add variance without new signal.

Sensitivity variants (log target, kg/ha for M2/M3, random forests) are in `model_comparison.csv`; none changes the decision.

## MLflow integration

Local SQLite store (`<mlflow_dir>/mlflow.db`), experiment `citrus-seasonal`: one parent run per candidate, one child run
per replay, logging parameters (model, feature set, target mode, seed, cutoff, dataset hash, config hash), training and
evaluation campaigns, git commit when available, site MAE (t), parcel MAE (kg), signed error, coverage, per-run charts and
error tables. Registry `citrus-harvest` has aliases `champion` and `candidate`; the registered bundle is a `pyfunc` wrapper
that also serialises B1, and each reload is checked against the saved bundle (`rtol=1e-9`).

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db      # then open http://127.0.0.1:5000
```

## Repository structure

```
configs/       default.yaml (real data), demo.yaml (synthetic sample)
data/          README.md; sample/ = synthetic data in the competition file schema
docs/          ARCHITECTURE.md, METHODOLOGY.md, MLOPS.md, HOW_TO_RUN.md
scripts/       audit_joins.py (join diagnostics on the real files)
src/citrus/    config, data, validation, features, baselines, models, evaluate, backtest, train, predict, monitor, tracking, synthetic, run
tests/         pytest suite on synthetic data
Dockerfile, .github/workflows/ci.yml, pyproject.toml, requirements.lock, MODEL_CARD.md
```
Runtime outputs (`reports/`, `models/`, `mlruns/`, `outputs/`) are created by the commands below and are not versioned.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.lock && pip install -e . --no-deps
```
Python 3.11+ (results produced on 3.13; Docker/CI use 3.12).

## Quick start (synthetic data, no confidential files)

```bash
python -m citrus.run --config configs/demo.yaml
```
Writes validation, backtest, MLflow store, versioned model bundles, forecast, monitoring and error reports under
`outputs/demo/`. Synthetic metrics are **not** real results.

## CLI commands

| Command | Purpose |
|---|---|
| `python -m citrus.validate --config configs/default.yaml` | schema and data-quality checks → `data_quality_report.json` (exit 1 on blocking errors) |
| `python -m citrus.backtest --config ...` | chronological replays, comparison, frozen decision, MLflow runs, `model_comparison.csv`, `error_analysis.md` |
| `python -m citrus.train --config ...` | fit on all labelled campaigns, save versioned bundles, register `champion` / `candidate` |
| `python -m citrus.train --set-champion <version>` | rollback or promotion without retraining |
| `python -m citrus.predict --config ... --output reports/forecast.csv` | batch forecast from the saved champion (`--model candidate`, `--parcels file.csv`, `--overwrite`) |
| `python -m citrus.monitor --config ... --forecast reports/forecast.csv [--actuals file.csv]` | monitoring report; evaluates when actuals exist |
| `python -m citrus.run --config configs/demo.yaml` | whole pipeline on the synthetic sample |

Real data: set `CITRUS_DATA_DIR` (or `data_dir`) to the folder with the private CSVs. Every command supports `--help`.
Forecast files are never overwritten silently.

## Docker

```bash
docker build -t citrus-harvest .
docker run --rm citrus-harvest                           # synthetic demo inside the container
```
Mounted real data, PowerShell:
```powershell
docker run --rm -e CITRUS_DATA_DIR=/data -v "${PWD}\private_data:/data:ro" -v "${PWD}\reports:/app/reports" citrus-harvest citrus.validate --config configs/default.yaml
```
Linux: `docker run --rm -e CITRUS_DATA_DIR=/data -v "$PWD/private_data:/data:ro" -v "$PWD/reports:/app/reports" citrus-harvest citrus.validate --config configs/default.yaml`.
The image contains synthetic sample data only, runs as a non-root user and defaults to the synthetic demo.

## Automated testing

```bash
python -m pytest            # synthetic data only
python -m ruff check . && python -m ruff format --check .
```
Tests cover schema errors, duplicate joins, aggregation reconciliation, unit conversion, missing-value flags, future-data
exclusion, label independence, history features, baselines, bundle reload, batch prediction, traceability, monitoring, rollback and an
end-to-end synthetic run.

## Monitoring and model lifecycle

`monitor` reports input quality, missing-feature rates, forecast distribution, change versus last campaign's actuals and, when
actuals exist, actual-versus-predicted by stable `unit_id` (model, human adjustment and baseline compared separately). Without
actuals it states that the forecast is unscored. Lifecycle: backtest → decision → train → registry aliases → predict → monitor
→ next season's backtest. Rollback repoints the alias to an earlier immutable bundle; forecasts record `model_version`,
`config_hash` and `dataset_hash`.

## Limitations

- Only four labelled campaigns and large season-to-season variation; weak evidence that any ranking generalises.
- Missing agricultural metadata: 25 units lack a Parcellaire record; missing areas make site totals incomplete.
- The December 1 cutoff is provisional; the inputs-do-not-help finding holds at that cutoff only.
- No actuals for 24/25: the forecast has no measured accuracy.
- No planner forecasts or prices: no business benchmark and no cost evaluation.
- 23/24 was examined during earlier exploratory work; it is an audit, not a clean test.

## Future improvements

Obtain the real booking date, dated planner forecasts and cost rates; investigate the 21/22 volume anomaly; add campaigns as
they arrive and rerun the backtest; fit prediction intervals only after their coverage can be checked on later seasons.

Further reading: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md), [docs/MLOPS.md](docs/MLOPS.md), [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md), [MODEL_CARD.md](MODEL_CARD.md).
