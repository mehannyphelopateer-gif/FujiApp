# DR100 brightness and detail regression check

## Result

All three historical brightness losses recovered before and after export. Each of the 32 DR100 photos improved against the better baseline on linear and decoded brightness and RGB and decoded ΔE00. Every whole-frame lightness and color detail error fell at both scales compared with guided detail. The three control PNGs remained byte-identical. The gallery passed navigation and synchronized 100% and 200% zoom checks.

| PNG mean error, guided → balanced | Brightness | RGB | ΔE00 |
| --- | --- | --- | --- |
| [12 development](../diagnostics/private-dr100-relight-development.json) | 0.013820 → 0.013805 | 0.015112 → 0.015099 | 2.300 → 2.298 |
| [20 historical](../diagnostics/private-dr100-relight-retrospective.json) | 0.010284 → 0.010258 | 0.011571 → 0.011550 | 2.172 → 2.165 |

Secondary measurements show some local tradeoffs. Mean gradient error on the strong-edge mask rose on 17 photos and texture gradient error rose on two. Both group means improved on both masks. The matched blocks covered 2,142 development and 4,492 historical patches. Matched lightness error fell on all 32. Matched color error rose on one development photo by 0.000016. Mean matched contrast response decreased slightly, so the whole-frame results do not imply every fine edge improved.

## Comparison

The [previous detail run](private-dr100-detail.md) improved RGB, color and full-frame detail but had three historical brightness regressions. Render the earlier perceptual correction, guided detail, and the new version from one inference in the private WebGPU app before reading the camera target. Compare each photo with the lower error of the two baselines for each brightness, RGB and CIEDE2000 measure. Count differences within 1e-8 as ties. Reconcile both baseline means and the original loss counts with the published results. Check the development baselines and controls byte for byte.

The four full-frame detail errors compare the new preview directly with guided detail using identical lightness and color high-pass residuals at σ 1 and 2. The secondary gradient, projection and patch diagnostics have different meanings. Integer patch matches are determined from guided detail for both outputs. Projection measures contrast along the reference direction and can increase or decrease independently of absolute error.

## Method

An initial test of removing the neighborhood average from brightness changes gave mixed results. Filtering low-contrast areas throughout the brightness range also missed two historical brightness checks. The final filter operates in square-root light. A separable 1:2:1 kernel measures local variation and the deviation from nearby pixels. The correction fades with increasing contrast and brightness, concentrating the change in low-contrast shadows. It applies a smaller correction to local red and blue deviations from gray and reconstructs green at the corrected luminance. At gamut boundaries it reduces chroma to keep the result representable. Other capture modes bypass the filter.

These are retrospective comparisons at 1536 pixels on the long edge. Aggregate results on the 20 historical photos informed design and strength selection, including checks of alternative filters on saved and unrounded private renders. The 12 development photos also informed the choice. Neither group is a blind test. There is no per-photo lookup, saved edit, exposure preset or target access in the correction. No new model was trained. The private experiment makes no change to the public renderer.

## Replay

From training with local fixtures and the previous private development outputs available, run the following. The gallery uses development photos and controls only.

```sh
node --experimental-strip-types --test private-dr100/test-*.mjs
python3 -m unittest test_private_dr100_detail test_private_dr100_relight
python3 private_dr100_relight.py development
node private-dr100/detail-gallery.mjs --relight
python3 private_dr100_relight.py retrospective
```
