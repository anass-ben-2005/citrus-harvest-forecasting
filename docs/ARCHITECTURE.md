# Architecture

## Principle
A batch pipeline of small, single-purpose commands that communicate through **files and a versioned model folder**, never through hidden
state. Each stage can be rerun alone; prediction never trains.

```mermaid
flowchart TD
    cfg[configs/*.yaml] --> all
    subgraph all[ ]
      V[validation.py<br/>python -m citrus.validate] --> BT[backtest.py<br/>python -m citrus.backtest]
      BT -->|decision.json| TR[train.py<br/>python -m citrus.train]
      TR --> MD[(models/&lt;version&gt;/<br/>registry.json)]
      TR --> REG[(MLflow registry<br/>champion / candidate)]
      MD --> PR[predict.py<br/>python -m citrus.predict]
      PR --> FC[forecast CSV + summary + metadata + forecast_log]
      FC --> MO[monitor.py<br/>python -m citrus.monitor]
    end
    BT --> ML[(MLflow runs)]
```

## Modules (`src/citrus/`)
| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | YAML + `CITRUS_DATA_DIR`, path resolution, config hash, `replay_plan`, git commit | - |
| `validation.py` | schema checks, `DataError`, `validate_keys`, data-quality report, parcel-file validation | - |
| `data.py` | load files, build units (parcel × site × campaign), aggregate Parcellaire, input manifest/hash | validation |
| `features.py` | cutoff-filtered inputs, history features, feature sets M1-M3 | data |
| `baselines.py` | `YieldTable`, B0 and B1 | - |
| `models.py` | CatBoost / random forest fitting, kg / log / kg-per-ha targets | features |
| `evaluate.py` | site MAE, signed error, parcel MAE, coverage, planning cost, report tables | - |
| `backtest.py` | `Workspace`, `replay`, selection rule, MLflow parent/child runs, reports | all above |
| `train.py` | final fit, versioned bundles, registry aliases, rollback | backtest |
| `predict.py` | `Forecaster`, `make_forecast`, site summary, traceable export | baselines, models, features |
| `monitor.py` | quality checks, flags, comparison with last year, evaluation with actuals | predict |
| `tracking.py` | MLflow setup and the pyfunc wrapper | - |
| `synthetic.py`, `run.py` | synthetic sample generator, end-to-end demo | all |

## Design decisions
- **Unit = parcel × site × campaign.** It is the finest level at which a seasonal total and history make sense; site totals are sums of units.
- **Forecaster object.** B1 and CatBoost share one interface (`predict`, `reference`) and one serialisation, so the registry, rollback and
  prediction treat them identically.
- **Files over services.** CSV for inputs/outputs, JSON for metadata, SQLite for MLflow: everything is inspectable and runs offline.
- **Config hash + dataset hash on every artifact** make a forecast traceable to the exact configuration and inputs.
- **Paths from config**, relative to the project root (`CITRUS_HOME` overrides), so Windows, Linux and Docker behave the same.
