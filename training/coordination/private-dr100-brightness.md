# Private DR100 brightness experiment

This is a local development comparison with verified, previously decoded X100VI frames. No release code, weights, protected evaluation cases or retired test photos were changed or used for fitting. The two previously observed failures motivated this test. These results are exploratory and do not carry forward a release or independence claim.

## Method

Use the nine existing DR100 support pairs from one training outing. At fixed linear luminance knots, estimate target/source ratios by median over non-clipped, low-gradient pixels per photo, then median over photos. Require at least three contributing photos at each interior knot. Interpolate unsupported regions, enforce monotonicity and anchor black and white. A leave-one-photo-out check within this single outing reduced sampled luminance MAE on all nine. It cannot measure generalization across outings.

On exact DR100 G inputs, calculate desired luminance from the source alone. Scale positive RGB toward that luminance and compress chroma toward gray when a channel would exceed one. Compare source colors with three-model neutral colors using the same fixed curve. The source-color option bypasses neural prediction for the corrected output. The private app still runs all three models for comparison. The Fuji target enters only after rendering. DR200 and DR400 retain the neutral average. The two previously problematic photos did not set coefficients, weights, or thresholds.

## Development results

All twelve DR100 development photos are from one outing. Errors are photo means against the same Fuji reference. L1 is absolute linear RGB error before display clamping. Luminance uses linear sRGB weights. ΔE00 uses display-gamut Lab.

| Version | Luminance MAE | Linear RGB L1 | Mean ΔE00 | L1 worse than as-shot |
|---|---:|---:|---:|---:|
| As-shot | .11357 | .12023 | 14.085 | — |
| Previous neutral average | .03729 | .04346 | 6.564 | 2 |
| Curve with model colors | .02486 | .03512 | 6.208 | 0 |
| Curve with source colors | .02486 | .03310 | 4.871 | 0 |

Source colors are the private gallery default. Versus the neutral average, luminance MAE improved on 5/12, L1 on 7/12 and ΔE00 on 7/12. The large improvements drive the means. Median L1 changed from .03336 to .03383. Median luminance error fell from .02713 to .02270. Photo 1 had the biggest luminance deterioration (+.00961). Photo 2 had the highest remaining luminance error (.03698). Photos 9 and 11 had luminance errors .08835 → .02319 and .09125 → .01726. Their signed biases fell from +.0780 and +.0905 to −.0053 and +.0062. No outcome-based per-photo switches were used.

Both Chromium WebGPU comparisons completed on all twelve DR100 images plus one DR200 and two DR400 controls. The three control PNGs matched byte for byte between before and after in both runs. The source-color browser L1 results matched independent NumPy measurements within 1e-6. Gallery verification loaded 90 image slots. No external requests were recorded. This does not test arbitrary RAF ingestion, mobile performance or unobserved camera conditions.

## Local replay

From the repository root, with existing local support data and exported models, run the following. Outputs remain under ignored checkpoints. The private build uses the app shell and its experimental tab with isolated assets. The test server binds only to loopback for the duration of each run.

```sh
python3 training/private_dr100_tone.py
python3 training/prepare_private_dr100.py
python3 training/verify_private_dr100_tone.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs"
node "$d/build.mjs" --source-color
(cd "$d" && node test.mjs && node test.mjs --source-color && python3 gallery.py && node verify.mjs)
```

Open `FujiApp.html` inside the local brightness directory. The reference and model outputs are private. Keep the gallery together with its adjacent image directories.
