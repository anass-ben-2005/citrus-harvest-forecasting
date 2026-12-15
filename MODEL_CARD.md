# Model card: citrus-harvest

## Intended use
Estimate seasonal tonnes (kg per parcel-campaign, summed per packing site) so a planner can check capacity before booking.
Run it beside the planner's existing process first. It is **not** a truck/day scheduler: there is no harvest-timing data.

## Models
| Role | Method | Version id pattern |
|---|---|---|
| champion | **B1**: median kg/ha for the same site × variety (fallback: variety, then global) × current area | `citrus-B1-<dataset hash>-<config hash>` |
| experimental | **M4**: CatBoost predicting kg/ha × area (area, tree age, site, region, variety, rootstock) | `citrus-M4-<dataset hash>-<config hash>` |

The planner-facing reference is **B0**: last year's production when the area is comparable (ratio 0.8-1.25), else global
median yield × area. Versions are immutable folders under `models/`; `models/registry.json` and the MLflow aliases point to them.

## Selection and evidence
Pre-specified rule applied to development campaigns only (23/24 never enters the choice, though its scores were seen in an early exploratory run): a model must beat the stronger baseline on **every** development campaign at equal coverage.
None did. Average site error (tonnes):

| | 21/22 (dev) | 22/23 (dev) | 23/24 (retrospective audit) |
|---|---|---|---|
| B0 previous year | 619 | 604 | 388 |
| **B1 (champion)** | 652 | 315 | 375 |
| M4 (experimental) | 625 | 347 | 435 |

23/24 was examined during earlier exploratory work: it is an audit, not an untouched test set. The final campaign (24/25) has no actuals, so its
forecast carries **no measured accuracy**.

## Data
Four labelled campaigns (20/21-23/24), 794 parcel-site-campaign units (aggregated from 1,629 monthly rows), 195 units to forecast.
The cutoff for time-dependent inputs is 1 December of the campaign start year: **provisional**, to confirm with the planner.

## Limitations
- Season-wide swings dominate: actual / forecast total was 1.64, 0.78, 0.79 for B1. Site errors of hundreds of tonnes are normal.
- Four seasons give weak evidence for any ranking of methods; no prediction intervals or confidence percentages are offered.
- 25 units lack a Parcellaire record; units without a valid area are flagged and make the site total INCOMPLETE.
- Irrigation and fertilizer (M3) did not help at the 1 December cutoff; other cutoffs were not tested.
- No planner forecasts or prices: no business benchmark and no cost evaluation on real rates.
- Model associations are not agronomic advice.
