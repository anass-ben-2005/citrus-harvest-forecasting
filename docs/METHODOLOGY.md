# Methodology

## Target and metric
Target: kg per (parcel, site, campaign). Primary metric: for each site, |Σ parcel forecasts − actual site total|, averaged over sites,
in tonnes. Also reported: signed site error (negative = capacity shortage), parcel MAE (kg), total error %, unit and area coverage,
and a planning-cost function that needs real shortage/surplus rates (none were available).

Worked example: site A forecast 120 t, actual 140 t; site B forecast 100 t, actual 80 t. The company total is exact (220 t) but the average
site error is 20 t and site A is 20 t short.

## Chronological backtest
Train on campaigns up to *c−1*, evaluate *c* (`config.replay_plan`). Features of the evaluated campaign use raw inputs, the cutoff rule
and only the labels of training campaigns. 21/22 and 22/23 are development campaigns; 23/24 is a retrospective audit because it was seen
during earlier exploratory work; 24/25 is an unscored forecast.

## Leakage controls (common pitfalls and how they are handled)
| Pitfall | Control |
|---|---|
| irrigation/fertilizer summed over the full campaign | filtered to `Date < cutoff` first (`features._agg_cut`) |
| target means computed over the whole dataset | no target-derived feature; native categoricals |
| lag production fitted/imputed with global statistics | NaN + `Has_N1`/`Has_N2` flags; baseline tables learned on training units only |
| shuffled splits | chronological replays only |
| hard-coded historical mean or ad-hoc multipliers on predictions | none; a bias correction is tested out of sample and reported in `error_analysis.md` |
| a join silently multiplying rows (1,629 monthly rows became 1,657) | duplicated Parcellaire keys aggregated before joining; join validated `many_to_one` |

## Cutoff
Default 1 December of the campaign start year (`configs/default.yaml`). Rationale: 1-8 % of a season's tonnes are harvested before it, so
the forecast is almost fully ex-ante. This is a **provisional business assumption**: the real booking date must be confirmed.

## Candidates and the decision rule
B0, B1 (no training), M1-M3 (CatBoost, raw kg), M4 (kg/ha × area on the best of M1-M3, chosen on development campaigns), M5 (random
forest, same setup). Rule: a model qualifies only if its site MAE is lower than the stronger baseline's on every development campaign at
coverage ≥ the baseline's; otherwise the baseline is the champion. This is implemented in `backtest.select_champion` and recorded in `decision.json`.
Sensitivity variants (log target, kg/ha of M2/M3, RF) are reported but cannot become the champion by themselves.

## Honest reading of the results
- Differences of 20-50 t between methods are within what one season of data can change; B0 vs B1 flips between seasons.
- The champion is chosen because it is simple and never clearly worse, not because it is accurate: errors of 300-650 t per site remain.
- Conditional claim: "irrigation and fertilizer do not help" holds for the 1 December cutoff only.

## Missing data policy
Missing area → unit flagged, forecast with the group median unit tonnage, site total marked INCOMPLETE (never presented as complete).
Unseen site × variety → broader yield (variety, then global) and a review flag. No history → flag; model handles `NaN` natively.
