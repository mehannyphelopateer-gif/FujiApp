# Budget-matched DR100 support study

The [frozen design](../diagnostics/dr100-support-study-design.json) defines an internal controlled follow-up to the previously completed neutral-WB study. The historical result remains FAIL (4/5). The nine candidate reference pairs have cleared source identity, alignment and scoped data-separation checks. They are intended for training-slot substitution in this proposed study; their training admission remains pending execution authorization.

## Comparison and update budget

The research question is whether nine low-ISO, auto-resolved DR100 scenes improve DR100 development retention of the neutral-WB treatment under the same total training budget. Reuse the six verified historical endpoints as controls. Run three paired seeds with fresh weights, G and neutral arms, with the historical architecture, objective, Adam and learning-rate schedule inherited unchanged. This requires six new runs of 9,100 updates each.

Every epoch substitutes nine existing update slots with one update for each of the nine candidates. This keeps the remaining 446 slots in exactly their original positions. The omitted historical identities are selected without replacement per seed, allocated proportionally by the historical capture-DR and WB strata. All 455 original FIT sources still appear at least 19 times per run; 275 appear 20 times. The nine new sources each appear 20 times. The candidate order and historical omitted slots are selected by salted metadata hashes. The design records every substitution and every reconstructed schedule fingerprint. Both WB arms use the same schedule.

| Per run | Historical control | Proposed support run |
| --- | ---: | ---: |
| Historical source updates | 9,100 | 8,920 |
| Candidate DR100 updates | 0 | 180 |
| Total optimizer updates | 9,100 | 9,100 |
| Independent seeds | 3 | 3 |

Per seed the 180 omitted updates comprise 13 DR200 W, 66 DR400 P and 101 DR400 W. The existing sole DR200 G source is retained for all 20 epochs. Relative to the previous study, the support intervention includes scene content, session, ISO, capture DR, and candidate geometry. The design estimates the effect of this combined substitution under a fixed budget. It cannot isolate a pure DR-conditioning effect.

## Candidate input contract

The candidate G inputs and original acquisition TIFFs are hash-pinned in the [fixed-snapshot result](../diagnostics/dr100-candidate-reference-fixed-snapshot-result.json). For each candidate, the prepared source is the previously verified historical normalized common window at 1026 × 1536. The target is the oriented, linear-area-resized original TIFF on the full corresponding grid. The expected working-pixel fingerprints are reproduced exactly. Both G and neutral arms receive the same candidate tensors and fixed reference.

The design adopts the existing conditioning formula with the observed resolved DR, yielding 0 for these nine. Their original Auto DR origin stays in metadata and provenance. This is an operational study assumption, without an independent claim of fixed-DR equivalence. The eight ISO 125 and one ISO 160 captures offer low-ISO support from one outing.

The derived pairs live in the isolated local `training/checkpoints/dr100-support-study-pairs/` cache. The `cache_dr100_support_study_pairs.py` host adapter recognizes the external drive's AppleDouble metadata companions and verifies actual array hashes. The committed pair receipt binds the resulting payloads. The original target caches and the previous study remain frozen.

## Evaluation and decision

The development roster stays the same 116 scenes, including 12 DR100 identity, 25 DR200 identity and 79 DR400 treated scenes. The historical controls are the verified endpoint evaluation records. Use the same CPU metrics and fixed epoch-20 endpoints. The primary analysis reports for each seed the absolute new-minus-historical mean CIEDE2000 change on the 12 DR100 development scenes for G and neutral, plus the change in the neutral-minus-G difference. A repeatable improvement in DR100 neutral retention requires neutral absolute error and the neutral-minus-G difference both to decrease in each seed. Report each seed and effect size regardless of outcome.

The new paired experiment uses the same five numerical screens as its predecessor, prospectively and separately. Record the DR200 and DR400 strata, p95 and normalized linear L1, scene-level changes, and in-sample candidate diagnostics. No candidate contributes to development or independent acceptance. The development roster has already been examined, so this is an exploratory follow-up. A result generalizing to alternate training references would need training-response evidence for those alternatives. The fixed-snapshot L1 uncertainty bound alone cannot establish it.

The [study data adapter](../dr100_support_study_data.py) routes historical pairs through the original validated loader and verifies the prepared candidates against the new exact fingerprints. The [candidate preflight](../diagnostics/dr100-support-study-candidate-preflight.json) passed paired identity, the planned zero condition, schedule reconstruction and rejection of candidate access through development. The [execution entrypoint](../run_dr100_support_study.py) and [execution binding](../diagnostics/dr100-support-study-execution.json) reuse the old trainer's generic update and resume loop in a separate run namespace. The execution binding checks the same software environment as the historical control. Synthetic report arithmetic checks confirm the new primary criterion rejects apparent improvement caused solely by worsening G. The full-pair preflight and disposable resume/update smoke checks precede the six production runs. The camera is unnecessary for this work.

## Readiness result

The [full data preflight](../diagnostics/dr100-support-study-full-preflight.json) passed all 580 unique pairs (571 historical, nine candidates) with identical paired targets and conditions. All 38 historical identity pairs and all nine candidate identity pairs were checked. The historical loader revalidated the existing bindings, including the frozen checkpoint fingerprint; no fitted model weights were loaded. Fresh random initialization reproduced all three historical initialization digests. The inherited synthetic exact-resume fixture passed with zero maximum weight difference, and stale and unknown checkpoint identities were refused. Synthetic report tests passed for both repeatable improvement and the case where G alone worsens.

At preflight, production optimizer updates were zero. Each old run completed about 2.4 hours after the preceding one on this machine, suggesting roughly 14–15 hours for all six new runs including their normal evaluation overhead.

## Completed outcome

The [disposable smoke](../diagnostics/dr100-support-study-smoke.json) passed, and the user [authorized production execution](../diagnostics/dr100-support-study-production-authorization.json) of the six runs. Each completed 9,100 updates and the fixed epoch-20 evaluation. The [completion verification](../diagnostics/dr100-support-study-completion-verification.json) checked all six endpoints, 54,600 total production updates, evaluation hashes, seven numerical canaries per endpoint and the independently reduced decision arithmetic. The [full report](../runs/dr100-support-study-report.json) and six evaluation records were committed and pushed in `93519d1`.

Absolute mean CIEDE2000 on the 12 DR100 development scenes decreased in both arms for every seed.

| Arm | Historical mean | Follow-up mean | Reduction |
| --- | ---: | ---: | ---: |
| G | 17.6293 | 7.4666 | 57.6% |
| Neutral | 18.9591 | 7.3781 | 61.1% |

The mean neutral-minus-G gap on DR100 changed from +1.3298 to −0.0885 across seeds. The preregistered repeatable-retention criterion failed because the paired gap increased by 3.3739 in seed 43, even as that seed's neutral absolute error decreased by 8.3361. The five prospective neutral-WB screens passed 4/5. Seed 42's mean neutral-minus-G error across the 37 identity development scenes was +0.2285, above the +0.10 margin. The new screen verdict is FAIL; the original frozen verdict also remains FAIL (4/5).

The completed internal study supports the substantial benefit of the budget-matched low-ISO DR100 substitution package for absolute DR100 development accuracy. Its preregistered neutral-retention decision is negative. The candidate session and geometry limits continue to apply. No independent acceptance tier was evaluated and no model was promoted to the app.
