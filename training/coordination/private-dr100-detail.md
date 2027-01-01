# DR100 fine detail in the private app

## Scope

Compare the [perceptual correction](private-dr100-perceptual.md) with the earlier calibration, then compare guided color directly against the perceptual correction. Use the same 1536-pixel working images, camera references, and private WebGPU renderer. All 12 development and 20 historical DR100 frames have been evaluated previously. These are engineering comparisons on known images. No native-resolution or new-shoot claim follows.

## Decision

**Experimental comparison only. Keep the previous correction.** In the [development run](../diagnostics/private-dr100-guided-development.json) all 12 DR100 photos improved on both scales of lightness and color detail, linear and PNG brightness and RGB, and PNG ΔE00. The three controls stayed byte-identical. In the [historical run](../diagnostics/private-dr100-guided-retrospective.json), all 20 improved on both scales, RGB and ΔE00, but brightness failed the per-photo gate on three before export and three after export. Worst increases were 0.00000294 linear and 0.00000191 decoded. The replay therefore exits with a regression warning on that group.

| Mean error, previous → experimental | Development | Historical |
| --- | --- | --- |
| Lightness detail, σ 1 | 1.0984 → 1.0920 | 0.9330 → 0.9228 |
| Color detail, σ 1 | 0.4365 → 0.4016 | 0.4566 → 0.4120 |
| Matched color detail | 0.5835 → 0.4968 | 0.6204 → 0.5383 |
| PNG ΔE00 | 2.321 → 2.300 | 2.225 → 2.172 |

The [original development](../diagnostics/private-dr100-detail-development.json) and [historical](../diagnostics/private-dr100-detail-retrospective.json) comparisons showed reduced color response in matched texture despite lower absolute error. With guided color the mean response improved from 0.744 to 0.759 and 0.790 to 0.806 respectively across 2,145 and 4,492 matched blocks. Neither reached unity. Mean matched lightness response fell by less than 0.0003 in each group. Matched lightness error increased on one photo in each group. Strong-edge error rose on 17 of 32, texture gradient error on four and flat-region gradient error on one. These diagnostics prevent interpreting the whole-image averages as full recovery of every edge.

## Measurements

- Decode the actual saved PNGs. Measure the mean absolute error of the high-frequency component of Lab lightness and both color channels separately at Gaussian σ of 1 and 2 pixels. Subtracting a Gaussian blur removes slow differences in tone. A sharper but noisier image can have higher error.
- Use the Fuji reference to define spatial masks from 3×3 Sobel lightness gradients divided by eight. Flat areas have magnitude below 0.25. Edges are the top decile with magnitude at least 1. Texture is the remaining area above 0.5. Measure gradient vector error and the projection of the prediction onto the reference. A projection of one means equal response in the reference direction. Extra uncorrelated noise can still be present.
- Separately compare 48×48 textured blocks at σ 1.25. Use the earlier output to estimate an integer displacement within ±4 pixels, discarding peaks on the search boundary, weak blocks and matches below 0.8 correlation. Both outputs use exactly the same blocks and displacement within each comparison. Report averages across photos. The two experiments use different baselines for matching and their block means are not directly interchangeable.
- Matching affects only this supplementary diagnostic. Full-image metrics use unchanged coordinates. The private app reads the target after computing both results. No per-photo overrides, reference pixels, filenames, or stored edits inform the predictions.
- Compare each frame against the previous correction using the existing 1e-8 tolerance for linear brightness and RGB, decoded brightness and RGB, and CIEDE2000. Verify earlier means and require identical control PNGs.

## Change

A local linear fit estimates the red and blue differences from gray as functions of brightness over a 5×5 patch. Brightness differences downweight unrelated neighbors. A regularization term limits noise amplification. Blend the estimate more in shadows, reconstruct green at fixed luminance and constrain all channels to gamut. For lightness, compute a mixed spatial difference in each channel. The squared cosine between these three values and the neutral axis measures their agreement. Raising agreement to the fourth power emphasizes patterns shared by all channels. These patterns receive less smoothing. The original local contrast, noise and highlight protections still apply. The correction does not move pixels.

An initial wider filter lost a small amount of RGB accuracy on a development photo. A narrower test recovered saved RGB there but increased color-detail error in some scenes. Both were rejected. Two intermediate approaches based on gradients at different distances also failed brightness checks. An additional experiment using the variance of surrounding pixels also lost brightness and was discarded. The historical comparisons informed the decision to continue investigating. These photos cannot serve as independent validation.

## Replay

After preparing the prior private graphs, fixtures and calibration, run from training. Only aggregate reports belong in version control. Historical fixtures and previews are temporary.

```sh
python3 -m unittest test_private_dr100_detail
node --experimental-strip-types --test private-dr100/test-*.mjs
python3 private_dr100_detail.py development --baseline
python3 private_dr100_detail.py retrospective --baseline
python3 private_dr100_detail.py development
node private-dr100/detail-gallery.mjs
python3 private_dr100_detail.py retrospective
```
