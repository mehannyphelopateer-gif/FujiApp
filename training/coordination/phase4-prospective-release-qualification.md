# Prospective release qualification · rehearsal only

The [prior screen](final-heldout-independent-validation-closure.md) is complete. The scored 94 and 20 remain retired. The original WB study failed its own gate. Neither result authorizes promotion. No fresh set is reserved, no seed selected and no new model trained or scored here.

## Reservation comes first

The project trip library's 731 RAF paths matched existing corpus entries by trip and filename. In calibration storage, the unmatched filenames were nine excluded attempts and six legacy shoot files with uncertain prior use. The 63 indexed home paths checked matched known names. This inventory establishes no eligible new set in the locations checked. Filename matches are not byte proofs or a global search.

[Section 7](../../docs/phase4-scene-adaptive-scope.md#7-untouched-acceptance-protocol) requires an untouched lock before design decisions. Everything below is a feasibility proposal. First reserve entire previously unused X100VI outings, by a dated prospective reservation or sealed existing folders with independent provenance. Keep image content, previews, rendered targets and outcomes closed. Record the planned sessions and boundaries before capture. Seal the full files and inventory before any fit. A custodian should separately verify original hashes, aliases, full historical roster separation including earlier experiments, reliable clock/date evidence, and gaps strictly over three hours from other sessions. Account for bursts, near duplicates and copies. Unresolved history or timing blocks use. No substitution from development, retired or excluded sets.

Reusing the historical architecture requires an explicit agreement that §7 applies to decisions in the new cycle. The new set cannot predate earlier research. If literal historical ordering is required, start a new design after reservation. Before any fit, record the interpretation, roster, one seed, preprocessing, router, exact score implementation and thresholds, final artifact procedure and supported settings in a dated freeze. No inference screen or selection on training results before that lock.

## Proposed capture card · wait for reservation

Target 81 new RAFs in three complete outings on separate days, each with 27 distinct compositions. The share is 14.9% of 464 + 81, 12.0% of 592 + 81 and 10.3% even counting 114 retired cases in the denominator. Those cases remain excluded. Use the same body, full-resolution RAW, fixed DR and the exact WB mode indicated. Check the clock against an independent dated record at each outing. Confirm settings first on separate disposable setup frames outside the reserved sessions.

| DR | White balance | Red | Blue | Photos per outing |
|---|---|---:|---:|---:|
| 400 | Kelvin 6600 | +1 | −3 | 7 |
| 400 | Auto normal | +4 | −5 | 4 |
| 400 | Auto normal | +5 | −6 | 4 |
| 200 | Auto normal | +3 | −4 | 4 |
| 200 | Auto normal | −1 | −5 | 4 |
| 100 | Auto white priority | 0 | 0 | 2 |
| 200 | Auto white priority | 0 | 0 | 2 |

Vary light and subject across outings. Rotate settings. Keep every original, including mistakes. No deletion, culling, post-hoc replacements or splitting an outing. Quarantine the whole session on any mismatch and resolve under the frozen rules before proceeding. Defer camera TIFF exports until the training-pool test passes.

Normal Auto settings above each occur in multiple fit sessions. DR200 normal Auto +3/−2 occurs once and stays in training-pool validation only. Both zero-shift G groups have just one training outing each. Include them to exercise both routes, count every regression against the gate, and treat their results as limited stress tests. Strong claims for these settings would need additional independent training outings and a revised prospective design. Never convert a reserved outing to training.

## If DR100 is a release priority

Recommend a second independent training outing before the design freeze, separate from all three reserved outings. Plan nine distinct DR100 Auto White Priority zero-shift scenes on another day. This mode matches seven of the original nine and the sole DR200 G example. The other two DR100 scenes are zero-shift Kelvin 5600 and 3000. The second outing would support White Priority coverage only. Require its own source, timing, alias, route, geometry, neutral reference and repeat checks before any admission.

This option would invalidate the 464-scene rehearsal for production. A proposed 473-scene, ten-session design keeps nine replacement slots per epoch. Alternate the two support outings across epochs when both are available, using all nine from the remaining outing when one is held out. That gives ten visits per support scene in the full fit and twenty in a support-out fold. Simply doubling replacement slots would require 360 distinct historical omissions from as few as 309 remaining scenes. Rebuild and review the schedules and exposure assumptions before proceeding. The second outing cannot be drawn from the 81 reserved frames.

## Rehearsal and proposed execution

Run `python3 training/phase4_release_preflight.py` and compare with the [aggregate receipt](../diagnostics/phase4-release-preflight.json). From training run `python3 -m unittest test_phase4_release_preflight`. The script checks three pinned metadata files. It neither reads image or model files nor proves source-byte isolation. The receipt verifies schedule reconstruction, not performance.

- All three historical full orders replay exactly. Every seed covers 455 historical fit scenes and nine DR100 support scenes once as tests. The 116 development scenes remain outside. Seven sessions use neutral for W/P and two use G. Only the predictor required by each test session needs fitting, assuming independent arms and fixed source dispatch.
- For each historical fold remove its entire session from parent permutations before recalculating the stratified 180 unique omissions. Replace nine slots per epoch with the support outing. Keep 20 epochs, batch one, cosine steps per epoch and no duplicate in an epoch. The width varies from 309 to 454. Fixing 455 slots would force repeats and change exposure. The support-only exclusion restores the exact historical 455-wide order with no substitutions. Total per seed is 20 × (8 × 455 − 455 + 455) = 72,800 updates across nine folds, including that last fold.
- The existing Kelvin report shows unchanged exact R/G 310/151 and B/G 455/302 after dropping each contributing session (3, 8, 11). Check fold-specific calibration provenance and all other learned preprocessing again at runtime. No held-session target statistics may affect a fit. Block any discrepancy. Preserve the exact source-only policy guards.
- Avoid retrospective best-seed selection. After reservation use one independently logged uniform draw (0 → 42, 1 → 43, 2 → 44), no redraw. Apply it to every fold and both final arms. Require fresh initial states matching the frozen seed. Prior endpoint files exist but have not been reverified for reuse. Budget for fresh fits.
- Run support-out first, then historical sessions by descending held size. Session 13 comes second overall and leaves just 16 of 131 DR400 Auto +4/−5 training scenes. Seal the epoch-20 endpoint before scoring. Compare finite mean absolute linear RGB error against the same aligned camera target on the same full working grid, using uncorrected as-shot G as baseline even for W/P. A strict increase fails, ties pass. No tolerance or rounding. Report color metrics separately. Any verified regression ends qualification and leaves the final set sealed. Report the untested remainder. Missing evidence or nonfinite results block passage.
- Only after all 464 pass, fit and seal both full endpoints under the frozen recipe, verify runtime equivalence, qualify camera references and run the independent set once. Require every reserved photo to pass the same rule. No retries based on scores, seed switching, unsupported-setting claims or automatic app changes.
