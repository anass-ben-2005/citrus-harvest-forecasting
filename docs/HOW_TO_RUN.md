# How to run

## 1. Install
```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.lock && pip install -e . --no-deps
```

## 2. Synthetic demo (no private data)
```bash
python -m citrus.run --config configs/demo.yaml
```
Takes about 1.5 minutes. Look at `outputs/demo/reports/`: `data_quality_report.json`, `model_comparison.csv`, `error_analysis.md`,
`forecast_24-25.csv`, `forecast_24-25_summary.csv`, `monitoring_report.md`. MLflow UI: `mlflow ui --backend-store-uri sqlite:///outputs/demo/mlruns/mlflow.db`.
Regenerate the sample: `python -m citrus.synthetic --out data/sample`.

## 3. Real data
```bash
export CITRUS_DATA_DIR=/path/to/private/data     # PowerShell: $env:CITRUS_DATA_DIR="..."
python -m citrus.validate  --config configs/default.yaml
python -m citrus.backtest  --config configs/default.yaml
python -m citrus.train     --config configs/default.yaml
python -m citrus.predict   --config configs/default.yaml --output reports/forecast.csv
python -m citrus.monitor   --config configs/default.yaml --forecast reports/forecast.csv
```
When 24/25 harvest totals exist: `python -m citrus.monitor --config configs/default.yaml --forecast reports/forecast.csv --actuals actuals.csv`
(columns `Campagne, Libelle Site, Num Parcelle, Tonnage (Kg)`).

## 4. Other tasks
| Task | Command |
|---|---|
| Forecast a planner's own parcel file | `python -m citrus.predict --config ... --parcels my_parcels.csv --output out.csv` (columns: Campagne, Libelle Site, Num Parcelle, Libelle Variete, Area_ha; optional Region, Plant_year, Porte Greffe) |
| Use the experimental model | `... predict --model candidate` |
| Roll back | `python -m citrus.train --set-champion <version folder name>` |
| Diagnose joins on the real files | `python scripts/audit_joins.py` |
| Tests / lint | `python -m pytest`, `python -m ruff check .`, `python -m ruff format --check .` |

## 5. Change the cutoff
Edit `cutoff` in the YAML, then rerun backtest and train (the config hash changes, so new model versions are created).

## 6. Docker
```bash
docker build -t citrus-harvest .
docker run --rm citrus-harvest                                   # demo
```
PowerShell with real data: `docker run --rm -e CITRUS_DATA_DIR=/data -v "${PWD}\private_data:/data:ro" -v "${PWD}\reports:/app/reports" citrus-harvest citrus.validate --config configs/default.yaml`
Linux: same with `$PWD/private_data`.

## Troubleshooting
| Message | Meaning |
|---|---|
| `Missing input files in ...` | wrong `data_dir`; set `CITRUS_DATA_DIR` |
| `<file>: missing columns [...]` | the file does not follow the schema in `validation.SCHEMA` |
| `decision.json not found` | run `backtest` before `train` |
| `models/registry.json not found` | run `train` before `predict` |
| `... already exists` | forecasts are not overwritten silently: add `--overwrite` or change `--output` |
| `trained on campaign ..., so forecasting it would be in-sample` | use `backtest` for historical evaluation |
