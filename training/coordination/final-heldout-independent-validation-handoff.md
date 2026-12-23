# Independent validation continuation

The user requested that Codex and Claude continue collaborating while they sleep. The camera acquisition is complete. The laptop and external drive can perform every remaining step without the camera.

## Verified evidence

- The [DR100 numeric report](../diagnostics/dr100-independent-validation-result.json) and [independent verification](../diagnostics/dr100-independent-validation-verification.json) pass for all three supported G endpoints on the complete 20-scene cohort. The average CIEDE2000 improvement over the incumbent is about 14.4%.
- [Native and browser runtime parity](../diagnostics/dr100-independent-runtime-parity-verification.json) passes for all three G endpoints. Both representative treated-input trials also pass [source-byte checks](../diagnostics/final-heldout-routing-input-canaries.json) and [native/browser parity](../diagnostics/final-heldout-runtime-parity-canaries.json) for all three neutral endpoints.
- The [camera-reference receipt](../diagnostics/final-heldout-reference-verification.json) verifies all 94 final-held-out references: 41 previously acquired, 53 new, zero missing or failed. The new set comprises 51 Kelvin-profile and two Auto-WB references. Original RAWs remain immutable. Two disposable staging copies differed only in one bounded XMP rating digit, proven by normalized whole-file SHA-256.

## Work in progress

The exact [94-source input plan](../diagnostics/final-heldout-routing-input-plan.json) is frozen. A local resumable browser process captures the as-shot arm, exact as-shot control, neutral treatment and independent treatment repeat for each source. Independent Python verification follows the complete set. Source capture, full treated runtime parity and final scoring have durable local continuation workers. The final scoring worker has verified and installed all camera references and waits for the complete input proof.

Full scoring uses the same three frozen G/neutral seed pairs, the historical working grid, and the previously specified fixed-geometry sensitivity comparison. The independent result will report all 94 treated DR400 scenes and the 20 already evaluated identity DR100 scenes, policy subgroup results, per-scene L1 regressions and alignment coverage. No final-held-out scoring has started at this handoff.

## Claude review scope

Review the committed validation logic and aggregate public receipts for concrete remaining weaknesses in source/reference binding, exact input parity, independent scoring/reproduction, recovery, and the scientific interpretation of the eventual verdict. Provide prioritized findings that Codex can address during the running input batch. The protected source identities, images, arrays, camera TIFFs, checkpoints, and individual held-out metrics remain local and are outside the peer review. Preserve the earlier failed study outcomes and previously frozen release prerequisites. No fitting, seed selection, app integration or deployment is part of this validation continuation.
