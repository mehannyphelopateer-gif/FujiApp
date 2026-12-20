# DR100 candidate reference qualification for fixed-snapshot diagnostics

## Completed evidence

- The [input manifest](../diagnostics/dr100-candidate-input-manifest.json) and [verification](../diagnostics/dr100-candidate-input-verification.json) bind nine genuine source-only G inputs. These are auto-resolved DR100, zero WB shift, eight ISO 125 and one ISO 160, from one outing. Seven use WB mode 1 and two use Kelvin (5600 and 3000).
- The [documented gap clearance](../diagnostics/dr100-candidate-documented-gap-clearance.json) and [all-protected-scope clearance](../diagnostics/dr100-candidate-all-protected-scope-clearance.json) establish source identity and the required greater-than-three-hour capture separation for the exact candidate and protected scope versions. The timing verdict uses corroborated calendar-date bounds. No protected pixels or sources were reopened in the fixed-snapshot diagnostic.
- The [reference verification](../diagnostics/dr100-candidate-reference-verification.json) records the camera and converter settings, source linkage and 16-bit TIFF integrity. The [repeat panel](../diagnostics/dr100-candidate-reference-panel-result.json) completes eight additional exports. The correct total is 22 TIFFs and 23 unordered within-scene comparisons (six renders in the first scene, two in each of the other eight). Coarse repeatability passes 23/23, pointwise repeatability passes 2/23, and exact native RGB repeatability passes 0/23.
- The [frozen fixed-snapshot plan](../diagnostics/dr100-candidate-reference-fixed-snapshot-plan.json) binds the original acquisition TIFF and every verified alternate, together with the G and sidecar hashes, existing code, geometry and data boundaries. All nine original TIFFs were selected as fixed snapshots before the G-reference discrepancy was measured. During execution the G/sidecar and TIFF bytes were checked around the reads.

## Fixed-snapshot result

The [result](../diagnostics/dr100-candidate-reference-fixed-snapshot-result.json) completes all 22 TIFFs on the independently selected historical common window, at 1026 × 1536. Registration passes 22/22, with the maximum p95 tile shift of 0.332 working pixels. The CIEDE2000 implementation passes its 34-pair published numerical self-test. A separate metadata comparison reproduced the original nine registration summaries within 1e-8 pixels, and all 23 archived repeat-pair L1 distances within 1.8e-17.

For a fixed output X and two observed references A and B on this grid, define L(X,A) as mean absolute normalized linear RGB error. Then `abs(L(X,A)-L(X,B)) <= L(A,B)`. For two fixed outputs evaluated against the same reference, the difference of their L1 scores can shift by at most `2*L(A,B)`. The acquisition-to-alternate bound takes the maximum observed distance to the original reference in each scene.

| Scope | One fixed-output L1 score | Difference of two fixed-output L1 scores |
| --- | ---: | ---: |
| Nine scenes, equally weighted | 0.000216545 | 0.000433089 |
| Largest individual scene bound | 0.000308091 | 0.000616182 |

An absolute difference in equally weighted fixed-output mean L1 strictly greater than the full-precision bound `0.00043308918084332025` is robust in direction to every observed choice of reference TIFF on the nine-scene grid. Smaller differences require inspection or direct scoring of the alternatives. This is a decision-specific bound and has no assumed perceptual or training-equivalence threshold.

The aligned, untrained G comparator's mean linear RGB discrepancy from these references lies between 0.060946 and 0.140158. Its discrepancy exceeds the acquisition-to-alternate sensitivity in all nine scenes. The largest observed change in G's mean CIEDE2000 is 0.000093 and in G's scene p95 CIEDE2000 is 0.000657. These are empirical changes for this exact comparator. CIEDE2000 has no general triangle-inequality bound, and the L1 result cannot bound differences in learned weights when training targets change.

**Disposition:** The nine original references and their observed alternatives are qualified for the fixed-snapshot working-grid diagnostic described above. The original exact-repeat and pointwise outcomes still apply. A different target renderer, grid, loss, study purpose or reference version needs its own relevant evidence. The original acquisition TIFFs, sidecars and candidate G containers are the reproducible input inventory for preparing a new study. Camera acquisition is complete for these nine.

## Study preparation

The [earlier support-data proposal](dr100-support-data-proposal.md) defines the remaining study decisions. The candidate evidence is now available to make them without further camera access.

1. Establish the new research purpose and scope. The original neutral-WB comparison had 455 FIT and 116 development rows, no DR100 FIT rows and 12 DR100 identity development rows. Its frozen result remains FAIL (4/5). The nine candidate captures provide potential low-ISO support from one additional outing. The existing DR100 acceptance exclusion remains valid.
2. Resolve the intended use of the auto-resolved DR100 metadata for conditioning. Preserve the truthful resolver and G provenance, and the existing WB policy. The nine are G identity inputs, so the measured source data have no W/P treatment contrast.
3. Freeze a purpose-specific geometry contract. The old [paired study](neutral-wb-paired-study-proposal.md) used the existing unmodified working geometry, and this diagnostic applies the historical window to G while retaining the full TIFF grid. Its input hashes permit exact reconstruction. Any new study should account for the geometry difference when attributing effects to additional data. All arms must use the same target geometry and the same hash-pinned acquisition snapshots for corresponding rows.
4. A new study reader and manifest can bind the existing nine candidate G containers and the fixed target fingerprints directly. The old `neutral_wb_study_data.Pairs` enforces the previous target-cache path, old roster, and conditioning formula. Any newly approved loader needs to preserve those frozen safeguards and place any new derived targets in its own scope. The existing target caches and previous experiment remain intact. No new cache or role-bearing manifest has been generated.
5. The new study design needs a controlled comparison, independently selected canaries and reproducibility checks as described in the earlier proposal. If a claim is intended to generalize across acquisition renders, the design needs corresponding training-response evidence, such as a prospectively specified repeat-target sensitivity run. The analytical fixed-output bound applies to later fixed predictions scored on these exact nine targets. Existing independent evaluation evidence stays separate.

No candidate is assigned a study role or condition here. Training admission remains false; this handoff is for a new bounded study decision using the completed local reference and clearance evidence.
