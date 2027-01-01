# Private DR100 perceptual color comparison

## Question and baselines

Six of the 20 historical photos had higher mean CIEDE2000 (ΔE00) error in the [source response calibration](private-dr100-radial.md) than in the earlier automatic preview. Test the same two baselines in the same private WebGPU run. Count a recovery only when the new decoded PNG error is at least as good as the earlier automatic preview. Check each photo against the better baseline for brightness and RGB before and after display encoding. As in the prior report, differences within 1e-8 count as ties. Lower is better.

## Result

The final private WebGPU run recovered six of six perceptual regressions. Every DR100 photo improved against both baselines for linear brightness and RGB, decoded PNG brightness and RGB, and decoded PNG ΔE00. The three DR200/400 controls had byte-identical outputs. The comparison gallery passed navigation and zoom checks in Chromium.

| Group | PNG brightness error | PNG RGB error | Mean ΔE00 |
| --- | --- | --- | --- |
| [12 development](../diagnostics/private-dr100-denoise-development.json) | 0.013917 → 0.013843 | 0.017093 → 0.015160 | 3.276 → 2.321 |
| [20 historical](../diagnostics/private-dr100-denoise-retrospective.json) | 0.010388 → 0.010315 | 0.013361 → 0.011661 | 3.573 → 2.225 |

Arrows compare the previous response calibration with the final private version. These are means of per-photo errors. The historical set was checked repeatedly during development.

## Method

- The nine existing fit pairs supply the coefficients. Add 18 normalized chroma terms to the source response. Divide channel differences from gray by linear luminance plus .02 to limit shadow noise. Blend toward the original calibration near white. Filter chroma with a separable range-weighted filter using neighboring luminance and color differences. Reconstruct green from luminance and the red and blue differences. Reduce saturation smoothly near black and compress chroma to preserve gamut.
- This first version held linear luminance fixed and recovered all six color losses. It reduced RGB and perceptual error in all 32 linear RGB and decoded color comparisons respectively. Independent channel quantization still changed brightness slightly on some saved previews. See the [development](../diagnostics/private-dr100-perceptual-development.json) and [historical](../diagnostics/private-dr100-perceptual-retrospective.json) results. This version alone missed the strict PNG requirement.
- For the second version, estimate a single shared sampling offset from corresponding corners on the nine fit pairs. Use a median within each photo, then the median across photos. At the 1536-pixel working size the fitted offset was about +0.112 horizontal and +0.134 vertical pixels. Sample the candidate with bilinear interpolation at that offset after fading back to the previous calibrated channels near white. This shifts the prediction by a fraction of a pixel and may soften fine detail. No change is made to the reference, crop, score grid or baseline. The final PNG uses the existing luminance-aware sRGB rounding. This recovered all six losses and passed on all [development photos](../diagnostics/private-dr100-aligned-development.json), but brightness error increased on seven [historical photos](../diagnostics/private-dr100-aligned-retrospective.json). Reject this variant.
- The third version uses the original grid. Smooth square-root luminance halfway toward a weighted mean of the center and its four neighbors, with Gaussian weights in distance (σ = 0.9 pixels) and brightness (σ = 0.025). All 12 development photos improved in linear light. One lost brightness and RGB accuracy in the PNG, with the brightness loss concentrated in near-white highlights. Historical brightness error increased on three linear and two PNG comparisons. Reject this intermediate experiment.
- An intermediate version preserved all saved results but missed one linear brightness check by 0.00000244. The latest version retains the previous calibration above .95 luminance, fades the correction over the preceding .15 and uses the same display rounding rule as the previous calibration. Estimate noise from mixed differences and variance in a 3×3 patch of square-root luminance. Only smooth when the mixed difference and center deviation agree in sign. Limit the correction to half the smaller magnitude after normalizing the mixed difference by six. Reduce strength where contrast is higher. Compress chroma if the new brightness would push a channel out of gamut. This may smooth low-contrast fine detail.
- No prediction uses a photo identifier, saved adjustment or reference. The app calculates the prediction before requesting the Fuji reference. Both comparisons run locally without serving protected photos to the network. The file checks and split definitions follow the [historical comparison](private-dr100-retrospective.md). The development gallery contains only development photos and controls.

The 12 development photos informed the design. The 20 historical photos were previously scored, and their aggregate results motivated this work. Their scores are retrospective engineering checks. They cannot establish accuracy for another shoot, a different lens or native-resolution export.

## Replay

From training, after the previous private response replay and with local fixtures and graph exports available, run the following. For the first comparison omit `--denoise`. To replay the rejected alignment experiment, first run `python3 private_dr100_offset.py` and replace `--denoise` with `--aligned`.

```sh
python3 private_dr100_radial.py --perceptual
node --experimental-strip-types --test private-dr100/test-*.mjs
python3 validate_private_perceptual.py development --denoise
node private-dr100/radial-gallery.mjs --denoise
python3 validate_private_perceptual.py retrospective --denoise
```
