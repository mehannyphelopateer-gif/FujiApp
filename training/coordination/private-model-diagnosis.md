# Private Provia comparison · development only

The eight preview photos were the first and last development rows of each DR and input group. All eight, and all 116 development rows, match Round 11's 599-scene training roster by filename, shoot and session in the pinned historical backup. This is a roster check, without a new historical byte audit. The newer models excluded these scenes from fitting. Round 11 has an advantage of prior exposure of unknown size. Its scores cannot establish which system generalizes better. Do not blend with it or use its predictions as training labels for this comparison.

The 583 approved rows comprise 467 historical fit and 116 development scenes. The neutral study excluded 12 unsupported **fit** presets from both arms. Its 455 fit scenes plus the nine support examples do not overlap the 116. There are only three development outings. The only zero-shift outing (14) contains all DR100 and DR200 development rows. Both other outings (7 and 12) are DR400. Session, DR and white balance vary together. Development already informed dispatch, and all comparisons below are exploratory.

## Evidence

Mean per-photo ΔE00 is computed from linear outputs converted to Lab. The gallery captions use 8-bit display images, which introduce small differences. Lower values indicate closer color.

- On the 116, Round 11 scores 4.999 and the newer routed seed 42 scores 5.591. On the 108 outside the gallery they score 4.944 and 5.543. The small gallery did not invent the gap.
- On the zero-shift outing the scores are 5.301 and 7.155. Seed 42's DR100 shadows average +4.9 L* and +9.5 a* relative to Fuji (too light and red). Its DR200 midtones average −2.2 a* and −4.0 b* (green and blue). All three runs show positive mean DR100 shadow lightness and negative DR200 midtone b*. These are scene-averaged signed errors, not proposed correction constants.
- In the separate matched 467-fit legacy versus linear study, pooled development errors are 7.637 versus 7.870. The direction reverses across seeds and sessions. This does not isolate the cause of the Round 11 gap.
- In the 455-fit paired study, switching from as-shot to neutral training and inputs reduces average DR400 Kelvin error from 6.732 to 4.642 and Auto from 5.104 to 3.985 across three seeds. Only five Auto development cases exist. With nine DR100 examples substituted into historical slots, the G predictor's DR100 error falls from 17.629 to 7.467 while DR200 moves from 6.989 to 7.074. The substitution also changes historical exposure. Keep these comparisons separate from the original Round 11 result.

## Private improvements without fitting

All averages use equal weights on unclamped linear outputs before display conversion. No Round 11 pixels enter these candidates. Each endpoint ran on its own input contract. For all 37 zero-shift rows the neutral and G input files have identical hashes. The alternative changes which predictors see those bytes. The 79 other rows always use the neutral predictors.

| Development comparison | Mean ΔE00 | Mean scene p95 ΔE00 | Mean linear L1 | Color wins vs routed 42 | L1 worse than as-shot G |
|---|---:|---:|---:|---:|---:|
| Round 11, seen during training | 4.999 | 10.264 | .02236 | 70 | separate input contract |
| Routed 42, private preview | 5.591 | 11.797 | .02660 | — | 1 |
| Routed 43 | 5.388 | 10.742 | .02804 | 79 | 2 |
| Routed 44 | 5.442 | 11.401 | .02624 | 74 | 2 |
| Three routed predictors per photo | 4.910 | 10.210 | .02550 | 100 | 2 |
| Three neutral predictors throughout | 4.656 | 9.967 | .02357 | 105 | 2 |
| Six predictors on zero shift, three elsewhere | 4.647 | 9.933 | .02386 | 106 | 2 |

The neutral average reduces error versus routed 42 in every session (4.351 → 3.686, 5.605 → 4.918, 7.155 → 5.662). Its 105 wins include 99 of the 108 photos outside the gallery. It reduces mean color error 16.7%, and linear L1 improves on 103 photos. The largest individual increase in mean ΔE00 is 2.217. Variability between runs is actionable. Exact causes of the remaining errors cannot be isolated from these comparisons.

The neutral average is a practical offline comparison candidate. Six passes on zero-shift scenes gain just 0.009 pooled ΔE00 and slightly worsen overall linear error. In DR100 the three-neutral average still trails Round 11 on these seen examples (6.564 vs 5.198). Two of twelve DR100 cases exceed the as-shot L1 baseline (.06592 → .08862 and .08062 → .08249). Both regressions occur outside the gallery. No other DR has this regression here. Preserve all cases and the original zero-regression rule. These diagnostics confer no qualification.

## Reproduction

From training, use Python with the existing NumPy and ONNX Runtime environment. Run in order.

1. `python3 diagnose_private_ensemble.py` replays all three routed predictors per scene. The maximum absolute difference from recorded per-photo L1 was below 0.00000008.
2. `python3 diagnose_private_identity.py` tests the neutral and pooled options on the 37 identical-input cases.
3. `python3 private_identity_baseline.py` computes the independent as-shot L1 baseline on all 116 rows.
4. `python3 summarize_private_ensemble.py` checks roster membership and joins the prior scores by photo. The detailed local output is in `checkpoints/private-fuji/ensemble/summary.json`.

Only development pairs and existing graph exports were used for inference. The private gallery compares the existing app previews to offline renders. App latency, memory and arbitrary RAF ingestion for the average remain untested. Before further tuning, test the hypothesis with session-separated folds on the existing fit pool under an explicitly exploratory protocol. Never use the retired cohorts for tuning. No new fitting, release evaluation, deployment or app change is part of this diagnosis.

Run `python3 inspect_private_regressions.py` after the summary for all neutral-average failures. Both original as-shot frames were darker on average than the camera references. The predictor overshot in both, with signed mean linear RGB differences changing from −.059 to +.075 and −.079 to +.079. Reference highlights (L* ≥75) contribute .0189 of the first .0227 L1 increase. Its ΔE00 rises 6.61 → 6.98. In the second, shadow error outweighs a small midtone improvement, while ΔE00 falls 14.49 → 10.77. A single global correction inferred from these two cases would be unjustified. Inspect exposure behavior with training-only cross-validation before proposing a correction.
