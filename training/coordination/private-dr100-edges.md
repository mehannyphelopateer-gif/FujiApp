# DR100 source geometry and edge accuracy

The private comparison recovered the [17 per-photo edge losses and two texture losses](private-dr100-relight.md). Every DR100 photo improved on strong edges, texture, flat-region gradients, full-frame lightness and color detail at both scales, linear and saved brightness and RGB, and saved ΔE00 against both previous versions. The DR200 and DR400 controls stayed byte-identical. See the [development](../diagnostics/private-dr100-edges-development.json) and [historical](../diagnostics/private-dr100-edges-retrospective.json) results.

| Mean error, balanced → registered | Development (12) | Historical (20) |
| --- | --- | --- |
| Strong edges | 5.479 → 2.389 | 4.332 → 2.057 |
| Texture gradients | 1.741 → 0.890 | 1.317 → 0.742 |
| PNG brightness | 0.013805 → 0.007873 | 0.010258 → 0.006019 |
| PNG RGB | 0.015099 → 0.009423 | 0.011550 → 0.007550 |
| PNG ΔE00 | 2.298 → 1.639 | 2.165 → 1.714 |

## Calculation

The old score counted photos with higher mean gradient-vector error across the reference strong-edge mask. It did not count individual edges. The mask definition, grid and tolerance of 1e-8 are unchanged. Each run computes guided color, balanced light and the new correction from the same source before loading the reference. The comparison checks the first two against their stored aggregate values. All three control pairs and all previous development PNGs are checked byte for byte.

A single translation failed to account for the opposing shifts seen in two native frame sizes. The source sidecar supplies the verified decoded dimensions. The [decoder metadata audit](../diagnostics/decoder-geometry-metadata-report.json) gives two X100VI windows, 7752 × 5178 and 7728 × 5149, with short-axis origins 6 and 24. The renderer samples 65% of the displacement toward a 7728 × 5152 frame. Its short-axis center is 2597.25 sensor pixels and its long-axis offset is half a sensor pixel. These are shared calibration choices, not exact camera specifications. The transform uses separable cubic interpolation with a local range limit to avoid overshoot. It slightly changes the field of view and which border pixels contribute. No photo names, individual adjustments, learned scene lookup, or reference pixels are used at runtime. Other modes and unknown sensor sizes pass through. Native dimensions must be supplied in display order.

## Local limitations

A separate check divided the same output grid into 48 × 48 tiles, starting at a four-pixel inset and retaining tiles with at least 32 strong reference pixels. Regional edge error fell in 3,904 of 3,908 development tiles and 6,597 of 7,104 historical tiles. It rose in 511 of 11,012 tiles overall. At individual strong pixels, 4,064,935 improved and 793,728 worsened. The correction improves alignment on average and cannot restore every individual feature.

The previous matched-patch diagnostic applies offsets measured on the old output to both versions. The correction moves features, making these offsets inappropriate for the new image. The original results remain under `matched`, including higher lightness and color errors on 24 photos. Two additional comparisons use the same 6,650 reference patches. At their actual canvas coordinates both errors fell on all 32 photos. With a separate best integer translation for each render, lightness error rose on 22 photos and color error on five. No translated or cropped region contributes to the primary scores. These results establish improved correspondence to the camera grid, with residual local softness and sampling differences.

Both groups informed design and calibration through retrospective measurements. No model training or live deployment occurred. Results are specific to these known images and 1536-pixel previews. Further shoots and native exports remain unverified.

## Replay

With the local fixtures and previous private app outputs available, run from training.

```sh
node --experimental-strip-types --test private-dr100/test-*.mjs
python3 -m unittest test_private_dr100_edges test_private_dr100_relight test_private_dr100_detail
python3 private_dr100_edges.py development
node private-dr100/detail-gallery.mjs --edges
python3 private_dr100_edges.py retrospective
```
