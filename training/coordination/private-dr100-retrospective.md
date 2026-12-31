# Private DR100 validation on existing photos

## Findings

The full pipeline beat the uncorrected neural average on both metrics for 17 of 20 photos. Relative to that average, mean linear brightness error fell 19.1% and RGB error fell 24.2%. Brightness improved on 19 and worsened on one (largest increase .001255). RGB improved on 18 and worsened on two (largest increase .004866). Every final result beat the unprocessed input on both measures. PNG comparisons gave the same win counts against neural, and perceptual color error improved on all 20 versus neural.

| Stage | Mean linear brightness error | Mean linear RGB error | Mean PNG ΔE00 |
|---|---:|---:|---:|
| As-shot input | .077344 | .078846 | 9.474 |
| Original neural average | .019765 | .026983 | 5.848 |
| Adaptive tone | .015833 | .020615 | 4.161 |
| With shadow lift | .015995 | .020580 | 4.155 |
| With automatic color | .015995 | .020447 | 4.166 |

Most of the improvement came from adaptive tone. The additional metering and color logic activated twice. The other 18 final PNGs matched the adaptive PNGs byte for byte. Shadow lift improved brightness once and worsened it once, raising overall brightness error by 1.02% versus adaptive alone. The color step reduced linear RGB error on both active photos and preserved their linear luminance, but slightly increased perceptual color error on both relative to shadow lift alone. Final RGB improved by 0.81% overall versus adaptive alone. These two activations provide limited evidence for the extra corrections. The full pipeline did not achieve a no-regression result. No parameters changed after scoring.

## Scope and comparisons

This is a retrospective check of the [frozen automatic pipeline](private-dr100-brightness.md) at commit `4949a2a`. The 20 existing DR100 G scenes were previously scored for [another system](final-heldout-independent-validation-closure.md). They were excluded from fitting and development of the private corrections. This is one previously evaluated collection, with ten low-ISO and ten high-ISO examples. It cannot establish release readiness or performance across cameras and sessions. Keep this collection out of tuning, model choice and future fresh acceptance claims.

We included the complete qualified set and checked the 20 distinct source hashes against all 455 neutral fit sources, 116 development photos and nine curve sources. The [previous readiness receipt](../diagnostics/dr100-independent-validation-readiness.json) also covers all 583 historical sources and nine candidates. The independent validation loader verifies the input seal, G file and sidecar, reconstructs the reference from the original TIFF, checks its hash and compares the reconstructed pixels exactly with the stored target. Measurements use the original working grid without realignment.

The isolated private app renders the three frozen neutral models in Chromium WebGPU. Each decision is complete before the Fuji reference loads. The test adds measurements and captures extra canvases after rendering. Browser requests are fulfilled locally without a listening server. No manual adjustments are used. Each photo contributes equally. Lower errors are better.

- The main comparison measures the final correction against the original three-model neural average on the same input. The identity baseline checks whether processing increases RGB error over the as-shot linear input.
- Adaptive includes the tone curve and the existing disagreement weighting. The shadow stage adds automatic exposure and shadow lift. The final stage adds color and luminance-aware rounding. A positive meter reading identifies the photos on which those extra steps can act.
- Linear scores measure mean absolute luminance and RGB errors before display encoding. The saved canvas PNGs are independently decoded to linear RGB, then scored for luminance, RGB and mean CIEDE2000 color difference. PNG scores include clipping and quantization. Differences within 1e-8 count as ties. All stage comparisons retain losses.

## Reproduction

With the verified local inputs, curve and graph exports available, run `python3 training/validate_private_color.py` from the repository root. It stages the private app and fixtures in a temporary ignored directory and prints aggregate JSON. The recorded run overlapped input verification and browser rendering by waiting for each pair's verification before use, and checked that the final geometry list matched the preflight list byte for byte. The replay completes verification first. Results are in the [aggregate report](../diagnostics/private-dr100-retrospective.json).
