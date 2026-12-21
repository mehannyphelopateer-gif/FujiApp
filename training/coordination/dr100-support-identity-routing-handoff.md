# DR100 retention diagnosis and source-policy routing validation

The completed [six-run support study](../runs/dr100-support-study-report.json) remains FAIL (4/5), with a negative preregistered repeatable DR100 retention decision. This is a separate exploratory follow-up to investigate those findings and test a targeted system-level correction.

## Remaining regression

The [saved-results analysis](../diagnostics/dr100-support-retention-analysis.json) decomposes the 37 identity development scenes across all three seeds. These scenes belong to session 14, and the as-shot and neutral study inputs are identical for each scene. The observed difference therefore comes from the fitted predictors' behavior on identical inputs.

Seed 42's mean neutral-minus-G identity difference of +0.2285 comprises a weighted DR100 contribution of +0.1884 and a weighted DR200 contribution of +0.0400. The largest positive scene gaps were DSCF1401 (+8.214, DR200), DSCF1402 (+8.118, DR200), DSCF1419 (+7.439, DR100) and DSCF1405 (+5.210, DR200). There were eight positive gaps in each of the two DR groups. Positive gaps summed to +38.7402 and negative gaps to −30.2862 across the 37 scenes. This explains how comparatively large individual regressions yielded a smaller aggregate failure. Every scene remains included in the subsequent routed validation.

For seed 43, every one of the twelve DR100 scenes improved in absolute mean CIEDE2000 in both arms. The G arm improved more than the neutral arm on all twelve, producing a +3.3739 increase in the paired gap. Consequently, the preregistered primary retention decision remains negative. These measurements describe the changed predictor behavior, and do not establish a unique training cause or justify changing capture-DR metadata.

## Tested correction

The [routing plan](../diagnostics/dr100-support-identity-routing-plan.json) binds the verified support-study endpoints, original metadata policy, development roster, code, evaluation records and metric tolerances. Dispatch is source-policy-based in every seed. G identity sources use the same-seed supported G predictor, while the W/P treatment sources use the same-seed supported neutral predictor. The 37 G and 79 W/P routes are identical across seeds. Each source uses one predictor and the original scalar condition, input, geometry and target. All three seed pairs are retained, with no fitting or final predictor selection.

This is a two-predictor system. It eliminates the collateral predictor difference for identity inputs by construction and retains the neutral predictor's treatment on W/P inputs. The earlier single-domain studies and their verdicts are preserved. This design was specified after examining their development outcomes, so its numerical screening result is exploratory.

## Verified internal result

The [routing report](../runs/dr100-support-identity-routing-report.json) contains 348 actual CPU forward evaluations, covering every one of the 116 original development scenes in each of three seed pairs. All selected endpoint mean CIEDE2000, scene p95 CIEDE2000 and unclamped linear RGB L1 scores reproduced exactly (maximum absolute difference 0 for each metric). The [verification receipt](../diagnostics/dr100-support-identity-routing-verification.json) independently recomputes the decisions from per-scene paired differences.

| Internal numerical screen | Routed result | Criterion | Verdict |
| --- | ---: | ---: | --- |
| Pooled development mean ΔE00 change | −1.2453 | ≤ −0.25 | Pass |
| Development mean change, every seed | −1.1558, −1.5853, −0.9948 | Each < 0 | Pass |
| Pooled scene p95 ΔE00 change | −1.0803 | ≤ 0 | Pass |
| Treated mean ΔE00 change | −1.8286 | < 0 | Pass |
| Identity mean ΔE00 change, every seed | 0, 0, 0 | Each ≤ +0.10 | Pass |

The routed system passes 5/5 on the previously examined development roster. On DR100, its mean absolute CIEDE2000 across seeds is 7.4666, a 60.6% reduction from the historical neutral predictor's 18.9591. The support-study neutral predictor's corresponding value was 7.3781, so routing changes that mean by +0.0885. The routed result retains most of the observed DR100 accuracy improvement while making identity retention exact with respect to the supported G comparator.

All five original protected scopes stay outside this diagnostic. The routing result is evidence for a candidate inference design and requires independent acceptance evidence for a release decision. The earlier paired and support study verdicts remain fixed. No app integration or best-seed selection was performed.
