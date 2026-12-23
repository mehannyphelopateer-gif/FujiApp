# Independent routed validation closure and release audit

The frozen numerical comparison passed all six checks, and the full calculation, input, reference and runtime evidence is independently verified. This closes the requested validation work. The original Phase 4 release gate remains incomplete.

## Results

The [complete comparison](../diagnostics/final-heldout-routing-completion-result.json) retained every one of the 94 DR400 scenes plus the separately evaluated 20 DR100 identity scenes, using all three paired seeds. It preserved the original 50 score receipts and used a metadata-only geometry amendment to complete the other 44 after the original dimension guard stopped the run. No saved score values were consulted to define the amendment.

| Primary decision | Observed | Required | Result |
| --- | ---: | ---: | --- |
| Pooled mean ΔE00 route change | −1.4248 | ≤ −0.25 | Pass |
| Mean ΔE00 change by seed | −1.4483, −1.4013, −1.4249 | Each < 0 | Pass |
| Pooled mean scene p95 change | −1.2533 | ≤ 0 | Pass |
| Treated mean ΔE00 change | −1.7280 | < 0 | Pass |
| Identity mean change by seed | 0, 0, 0 | Each ≤ +0.10 | Pass |
| Routed linear L1 regressions versus as-shot identity | 0/342 | Zero | Pass |

On the 94 treated scenes, mean ΔE00 decreased from 6.2524 to 4.5244, a 27.6% reduction against the same-seed supported G comparator. The pooled reduction including the identity branch was 22.1%. Fourteen of the 282 treated scene-seed comparisons had a higher mean color error than supported G, despite zero linear L1 regressions against the unprocessed as-shot identity baseline.

| Source policy | Scenes | Mean ΔE00 G | Mean ΔE00 routed | Mean scene p95 change |
| --- | ---: | ---: | ---: | ---: |
| Kelvin 6600, exact tested shift | 92 | 6.2805 | 4.5215 | −1.5623 |
| Auto WB | 2 | 4.9565 | 4.6587 | +0.4265 |
| DR100 identity | 20 | 7.3602 | 7.3602 | 0 |

The Auto-WB sample is too small for a reliable general performance claim, and its mean L1 and p95 are slightly worse than supported G. The identity difference is zero by the routing rule. The [separate historical DR100 comparison](../diagnostics/dr100-independent-validation-result.json) improved mean color error by about 14.4% against the selected incumbent and passed all three seeds. The [incumbent roster/time audit](../diagnostics/dr100-incumbent-roster-timing-audit.json) confirms no recorded filename overlap with the 599 training and 76 monitor scenes in the contemporaneous Round 11 roster, and the registered November 13 results precede the November 17 DR100 shoot. The current 583+9 SHA clearance is independently recorded; the audit did not rehash all 675 historical incumbent sources. The DR400 comparison uses supported G as its comparator. There is no independent DR200 coverage.

The 69 original-geometry scenes had registration screen passes of 0/69 before the fixed historical window and 68/69 afterward. The 25 alternate-geometry scenes passed 25/25 both before and after their historical common rectangle. The fixed-window comparisons are supplementary. The treated mean ΔE00 difference remains favorable at −1.7871 after these fixed-window adjustments. The unaligned primary grid includes spatial discrepancies, and one scene still fails the fixed-window diagnostic.

## Verified evidence and scope closure

- All 94 camera references verified, including all 53 fresh exports. [Reference receipt](../diagnostics/final-heldout-reference-verification.json).
- All 94 independent input controls and treatment repeats verified. [Input receipt](../diagnostics/final-heldout-routing-input-verification.json).
- All three supported G and all three treated runtime endpoints passed native ONNX, Chromium WASM and WebGPU parity for their respective full independent inputs and synthetic DR conditions. [G parity](../diagnostics/dr100-independent-runtime-parity-verification.json), [treated parity](../diagnostics/final-heldout-runtime-parity-verification.json).
- The original two canaries reproduced 12 endpoint results before resumption, the third alternate-geometry canary reproduced six, and the independent aggregate arithmetic matched. The direct alternate implementation on the two original canaries also reproduced all primary metrics. All reported discrepancies were zero and all 25 original scorer dependencies remained bound. [Score verification](../diagnostics/final-heldout-routing-completion-verification.json), [primary equivalence](../diagnostics/final-heldout-completion-primary-equivalence.json), [dependency verification](../diagnostics/final-heldout-completion-dependency-verification.json).
- Actual Claude reviewed the original implementation, the recovery, the implemented completion and the final aggregate. Its review confirmed the measured paired result and identified the additional integrity checks that passed. [Peer-review record](final-heldout-geometry-completion-peer-review.md).

Both evaluated cohorts are now scored. Preserve them as fixed evidence, outside new fitting, model selection, threshold selection or fresh acceptance claims. The current routed system's fitting and separate development decisions are source-disjoint from the 94-scene scope. The [historical roster audit](../diagnostics/final-heldout-historical-roster-overlap.json) also establishes exact membership of 33 of those sources in the older Phase 3 train roster, 8 in validation and 6 in held-out. Eight different sources occur in the Phase 2 training roster, for at least 55 distinct matches across the two historical manifests. The original Phase 4 corpus record acknowledged existing old-experiment statistics for some reserved sources. Historical roster membership and indirect historical research influence limit first-ever independence, even though the current experiment's approved and candidate source boundaries passed and its predictors were freshly initialized. The audit starts from Shoot+filename and verifies exact alias hashes; it leaves renamed copies, near-duplicates and individual historical evaluation outcomes unmeasured.

## Original release-gate audit

The controlling historical specification is [Phase 4 §7](../../docs/phase4-scene-adaptive-scope.md). Its four clauses are reproduced here so the numerical result cannot be mistaken for satisfaction of the full release protocol.

| Original clause | Evidence and status |
| --- | --- |
| A final held-out test set, sized proportionally to the larger corpus, selected and locked before any model architecture or training decision is made, respecting capture-session group boundaries. | The historical 94-scene roster was reserved as a whole session, 12.9% of the original 731-scene corpus. The [current source separation receipt](../diagnostics/dr100-candidate-all-protected-scope-clearance.json) records complete alias/source coverage, matching alias bytes, disjoint source SHA-256 and a documented greater-than-three-hour gap. Historical Phase 2/3 roster overlap is disclosed above. The present cohort is now scored and cannot be reused as fresh acceptance for a future candidate. |
| Zero access or inspection of the held-out set until the architecture and training procedure are fully frozen. | Explicitly authorized boundary metadata and checksum checks preceded evaluation. The current support-study training design was frozen in `fb15769`; the source-only exploratory G/W/P dispatch was frozen in `d52b546` from development results; detailed final-held-out readiness followed in `6f6b31c`. The full score plan `855dafa` followed source/reference qualification. No current holdout-driven fitting or best-seed selection was performed. Literal historical absence of any access across earlier projects cannot be claimed. |
| Every training scene must be at least as good as no correction at all, scored under proper leave-one-out or leave-one-session-out before the held-out test is ever run, and the held-out test is run exactly once. | **Not completed.** The current routed system has internal development and independent held-out comparisons, and zero observed L1 regressions versus identity on these evaluated cohorts. No proper route-specific out-of-fold coverage of every training scene was executed before this score. The original ordering cannot be repaired with these now-scored scenes. The existing Phase 4 metric convention defines regression by model linear L1 exceeding identity L1 (see the Round 11 per-scene diagnostic specification and `training/run_round11_drconditioning.py`). |
| Phase 3 stays frozen and unshipped regardless of Phase 4's progress until Phase 4's own held-out test passes this gate. | The candidate system is not promoted to the app. The original Phase 3 freeze and earlier failed WB-study decisions are preserved. The present numerical screen does not clear the independent LOO/LOSO prerequisite. |

The remaining strict acceptance work would require a prospective session-grouped design. Historical fit metadata spans eight sessions across 455 scenes; the nine budget-matched DR100 support inputs form an additional outing and would need out-of-fold coverage if included. The fold procedure, independently determined candidate/seed rule, exact metrics and supported scope must be frozen before execution. A fresh final set must be locked before the prospective cycle and remain closed until the training-pool gate passes. Reusing an architecture already chosen from earlier research requires an explicit documented interpretation of the original ordering, or an entirely new prospective cycle. The user can decide that scope before any further training.

No new capture, fitting, model selection, application integration or deployment was performed in closing this audit.
