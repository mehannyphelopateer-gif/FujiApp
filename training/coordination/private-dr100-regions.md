# DR100 regional edge comparison

## What changed

The [previous source geometry correction](private-dr100-edges.md) improved every photo on average but raised edge error in 511 of 11,012 regions relative to balanced light. This follow-up compares balanced light, the previous edge correction and the new output at the same canvas coordinates. Every retained region has at least 32 strong reference pixels. The grid still uses 48 × 48 regions starting four pixels in, with the same reference mask and 1e-8 tolerance.

## Results

All 3,908 [development](../diagnostics/private-dr100-regions-development.json) and 7,104 [historical](../diagnostics/private-dr100-regions-retrospective.json) regions improved against both baselines. This recovers 4 and 507 earlier losses respectively with zero new regional losses. Each of the 32 photos improved on all primary errors including both scales of lightness and color detail and linear brightness and RGB. All three DR200/400 controls remained byte-identical.

Mean errors compare the previous edge correction to the new private output. Brightness, RGB and ΔE00 use decoded PNGs.

| Metric | Development (12) | Historical (20) |
| --- | --- | --- |
| Strong edges | 2.388705 → 0.232589 | 2.056974 → 0.293265 |
| Texture | 0.889651 → 0.158361 | 0.742298 → 0.179732 |
| Brightness | 0.007873 → 0.003284 | 0.006019 → 0.002476 |
| RGB | 0.009423 → 0.005356 | 0.007550 → 0.004536 |
| ΔE00 | 1.639130 → 1.217265 | 1.714123 → 1.375054 |

Strong pixels within regions can still disagree. Across the entire strong mask 4,586,774 individual pixels improved and 274,203 worsened against the previous correction. The separate matched-patch diagnostic holds the earlier version's integer offsets fixed. Under those offsets lightness error rose on 14 photos and color error on three. Comparing at actual canvas positions and independently locating the best integer match for each version both lowered the two mean errors on every photo. No patch translations enter the primary measurements.

The geometry-only trial left 320 regions worse than balanced and missed full-frame safeguards. Transferring a fine lightness band recovered the original 511 but introduced a new loss and increased color errors. We compared shadow filters and rounding rules on the same data, then tested the selected shared rule in the private browser. A second preparation from the source files reproduced all 32 guides and maps. The 20 historical baseline and reference PNGs matched a separate run byte for byte. Only aggregate reports are retained in version control.

## Private rendering path

1. Check the original RAF against its source hash. Decode its built-in 4416 × 2944 as-shot JPEG in display orientation. Area-average linear light to the private canvas and retain lightness, a fine detail band and a local contrast weight. A shared short-axis adjustment compensates for an observed crop difference of about one native pixel.
2. Estimate correspondences against the decoded RAW using high-pass lightness and forward and reverse tracking. Reject inconsistent tracks. A robust fit estimates two translations, two scales and two radial terms. Reject weak coverage, high residuals and excessive displacement or deformation. Sample balanced RGB once with bounded cubic interpolation. The two paths both start from balanced RGB.
3. Use the preview for fine lightness differences. Remove slow changes with three box filters. Give more weight to the RAW in quiet areas. Smooth color differences separately with a small binomial filter in a lightness-dependent scale. Blend the new lightness with the previous registration where both agree, with a maximum influence of 0.2 L*. Reconstruct green at fixed luminance and limit saturation to fit the gamut. The previous renderer remains the fallback. Other dynamic ranges pass through unchanged.
4. Below 16 L*, taper in a noise filter with Gaussian scales of 0.65 and 2 pixels. At or below 8 L*, allow a single channel to move one code if the reduction in squared luminance error outweighs half the increase in squared RGB error. Other pixels use nearest sRGB codes on the new path. The baselines retain their original rounding.
5. Render before requesting the evaluation TIFF pixels. The comparison uses actual WebGPU output and saved PNGs. Each run verifies both earlier versions against archived aggregate metrics and checks development baselines and controls byte for byte.

The embedded JPEG is a camera rendering created at capture. It shares camera processing and geometry with the X RAW Studio reference. This is a hybrid preview-assisted method. It requires the original RAF and a local Python preparation step in the private test. No target patches, per-photo parameters stored in code, file-name branches or new model weights enter the renderer. All calibration decisions and repeated checks used known photos. These results do not measure independent generalization, full-resolution quality or other camera recipes.

## Replay

Run from training with the private fixtures and previous edge outputs available.

```sh
node --experimental-strip-types --test private-dr100/test-*.mjs
python3 -m unittest test_private_dr100_edges test_private_dr100_relight test_private_dr100_detail
python3 private_dr100_edges.py development --regions
node private-dr100/detail-gallery.mjs --regions
python3 private_dr100_edges.py retrospective --regions
```
