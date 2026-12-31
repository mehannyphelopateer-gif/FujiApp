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

## Adaptive brightness follow-up

This private version uses the previous source-color correction as its baseline. A diagnostic blend probe used the twelve known development photos before choosing the rule, so the results describe tuning on those photos. No new data was collected. The rule depends only on the RAW decode, the fit-derived curve and three neutral model predictions. At render time the camera reference is read after both outputs have been computed.

Compute the frame mean absolute difference between the curve luminance and the unclipped neural luminance. Let s be the largest luminance MAE of the nine within-outing curve checks (0.040559). As disagreement increases from 0.5s to 1.5s, use a smooth cubic transition from one-third model weight to zero. Blend in linear light, bounding the model luminance to [0,1] after measuring disagreement. Keep source chromaticity subject to the existing gamut limit. A zero weight returns the curve output unchanged. The weight is a heuristic, not a calibrated uncertainty estimate. Photo indices occur only in test assertions and gallery labels.

| Photo | Previous brightness error | Adaptive brightness error |
|---|---:|---:|
| 1 | .027976 | .022877 |
| 2 | .036980 | .036112 |
| 3 | .031351 | .025560 |
| 4 | .030224 | .025613 |
| 6 | .021075 | .014561 |
| 7 | .022208 | .016465 |
| 10 | .017094 | .015436 |
| 9 | .023189 | .023189 |
| 11 | .017265 | .017265 |

The seven requested photos improved from .026701 to .022375 mean luminance MAE (16.2%). Their average highlight contribution to error increased slightly, .000452 to .000483. Photo 1 remains behind the original neural average (.01836). All twelve improved from .024865 to .021960 on average, with ten lower errors and two ties. Mean ΔE00 fell from 4.871 to 4.559. No linear RGB L1 regression against as-shot occurred. The two zero-weight DR100 outputs and all three controls were byte-identical to their previous private app PNGs. Maximum browser vs native luminance MAE discrepancy was below 0.000000011. All fifteen cases used Chromium WebGPU.

After running the previous local replay, stage the current scripts and run from the repository root. These commands retain the previous gallery.

```sh
python3 training/prepare_private_dr100.py
python3 training/private_dr100_adaptive.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs" --adaptive
(cd "$d" && node test.mjs --adaptive && python3 gallery.py --adaptive && node verify.mjs --adaptive)
(cd training && python3 -m unittest test_private_dr100_adaptive)
```

Open `Adaptive.html` in that directory to compare the two curves or switch to the earlier comparisons. Only prepared frames were tested. This requires running three models per photo and is not a release candidate.

## Manual photo 1 edit

The private exposure control operates on the adaptive result. For a slider setting e in stops, gain g is 2^e. For each pixel with peak RGB value p it scales all channels by g / (1 + (g − 1)p). This gradually reduces the lift toward white. Reset returns the original frame. The slider is available on all of the private DR100 G examples. It saves the value by decoded frame digest and dimensions in local browser storage for that origin. The exported gallery retains the renders when the temporary test browser closes.

I chose +0.30 stops for photo 1 after comparing exposure settings against its known Fuji reference. The setting is applied via the private app slider. There is no automatic photo-specific rule. The model and its automatic scores stay unchanged.

| Photo 1 | Linear luminance MAE | Linear RGB L1 | Mean ΔE00 |
|---|---:|---:|---:|
| Original three-model neural average | .018362 | .032755 | 4.735 |
| Automatic adaptive correction | .022877 | .043770 | 5.517 |
| Manual exposure edit | .014107 | .030813 | 4.512 |

Luminance MAE on the decoded 8-bit preview PNGs was .018351, .022890 and .014130 respectively. The manual edit improves mean brightness accuracy but slightly increases the highlight contribution to absolute luminance error versus adaptive (.000567 to .000648). It remains below the original neural highlight contribution (.001403).

After the adaptive replay above, stage the latest scripts and run from the repository root.

```sh
node --experimental-strip-types --test training/private-dr100/test-exposure.mjs
python3 training/prepare_private_dr100.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs" --edits
(cd "$d" && node test.mjs --edits && python3 edits_gallery.py && node verify.mjs --edits)
```

Open `Exposure.html` to compare the edited preview with either baseline and Fuji. The browser test checks all prior automatic PNGs, rejects changes on the other fourteen frames and exercises reload, reset and reapplication. The edit is specific to this development example and provides no evidence of generalization.

## Automatic exposure in the private app

The private build with `--auto-exposure` meters the mean linear luminance of the adaptive preview and the three-model average before loading the reference. It never looks up an edit. The existing adaptive weight is zero outside DR100 G and when the curve and neural estimate disagree strongly.

For a positive adaptive mean below 18% gray and a brighter neural estimate, take the smallest of half a stop, half the distance to gray in stops, and the distance to the neural estimate in stops. Multiply by the square of the adaptive weight normalized to its maximum of one third. Apply the existing highlight roll-off. Otherwise leave pixels unchanged. This is a heuristic. A deliberately dark scene could be lifted.

We inspected the existing development examples while designing this rule. The nine curve fit pairs produced no lift in a separate local check, so they cannot validate the positive adjustment. These measurements are from known examples and give no independent evidence of performance on new photos.

| Photo | Automatic lift in stops | Previous luminance MAE | New luminance MAE |
|---|---:|---:|---:|
| 1 | +.1104 | .022877 | .017802 |
| 3 | +.0180 | .025560 | .025361 |
| 6 | +.0887 | .014561 | .013502 |
| 7 | +.0470 | .016465 | .016187 |

Photo 1 beats the original neural luminance MAE of .018362. Its RGB L1 improved from .043770 to .038391 and still trails neural at .032755. The reference-guided manual edit remains closer at .014107 luminance MAE. Decoded PNG luminance MAE also improved on all four adjusted frames. The remaining eight DR100 previews and three controls match the previous adaptive PNGs byte for byte.

After the adaptive replay, run from the repository root and open `Automatic.html` in the private output folder.

```sh
node --experimental-strip-types --test training/private-dr100/test-exposure.mjs
python3 training/prepare_private_dr100.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs" --auto-exposure
(cd "$d" && node test.mjs --auto-exposure && python3 edits_gallery.py --auto-exposure && node verify.mjs --auto-exposure)
```

## Automatic shadow lift

The private `--shadows` mode keeps the previous frame meter. For metered lift s, pixel luminance Y and middle gray g = 0.18, apply min(0.5, s × (1 + (2g / (g + Y))²)) stops through the existing peak RGB shoulder. At middle gray this doubles the metered lift up to the cap. Darker tones receive more lift and bright tones approach the previous output. Zero preserves the original buffer. The meter and curve complete before the reference loads. The manual edit is only used for scoring and gallery comparison.

We explored shadow strengths and falloff on subsamples of these same development photos before the full private browser run. The nine fit pairs previously produced zero metered lift. They cannot validate the new behavior. New scenes, particularly intentionally dark ones, remain untested.

| Photo | Previous automatic luminance MAE | Shadow lift luminance MAE |
|---|---:|---:|
| 1 | .017802 | .013990 |
| 3 | .025361 | .025004 |
| 6 | .013502 | .012939 |
| 7 | .016187 | .015647 |

For photo 1 the manual edit scored .014107. The small brightness advantage survived 8-bit PNG export (.014014 vs .014130). Automatic RGB L1 improved from .038391 to .031947, still above the manual .030813. The comparison measures per-pixel luminance error and does not imply visually identical output.

After the manual and automatic replays, run from the repository root. Open `Shadows.html` in the private folder for the comparison.

```sh
node --experimental-strip-types --test training/private-dr100/test-exposure.mjs
python3 training/prepare_private_dr100.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs" --shadows
(cd "$d" && node test.mjs --shadows && python3 edits_gallery.py --shadows && node verify.mjs --shadows)
```

## Automatic color after shadow lift

The private `--color` mode uses the existing exposure meter and shadow curve. For each pixel it takes the neural RGB channels minus neural luminance, scales that difference toward gray just enough to stay in gamut at the new luminance, and blends the resulting color with the shadow preview. The weight is twice the fraction of final luminance contributed by the lift, capped at one half. Pixels with no lift keep their original color. All rendering decisions precede reference loading and the manual comparison is confined to tests and the gallery.

The app checks luminance preservation per pixel within 1e-7 and tests the change in mean absolute luminance error within 1e-8 for floating point rounding. The largest observed absolute change in the mean was below 4e-12. The first PNG pass with independent channel rounding raised photo 6's brightness error by about 0.0000003. The final display pass considers the adjacent bounding sRGB code on each channel and changes at most one code per pixel to minimize the difference from the intended luminance. The gallery checks decoded PNG errors against the previous previews with no allowance for increases.

| Photo | Previous RGB L1 | New RGB L1 | Luminance MAE before and after |
|---|---:|---:|---:|
| 1 | .031947 | .028475 | .013990 |
| 3 | .038104 | .037456 | .025004 |
| 6 | .025880 | .022157 | .012939 |
| 7 | .028250 | .026218 | .015647 |

Photo 1's manual comparison scores .030813 RGB L1 and .014107 luminance MAE. We inspected subsamples of the four known lifted photos when choosing the color blend. The rule has no per-photo settings. Results from this development set do not establish performance on new scenes.

On the final decoded PNGs the mean CIEDE2000 color difference for photo 1 fell from 4.511 to 3.443 (manual 4.516). It also fell on photos 3, 6 and 7. Decoded photo 1 RGB L1 was .028482 and luminance MAE was .014007. These figures use the same Fuji PNG and sRGB decoding for each comparison.

After the shadow replay, run from the repository root. Open `Color.html` in the private folder.

```sh
node --experimental-strip-types --test training/private-dr100/test-exposure.mjs
python3 training/prepare_private_dr100.py
d=training/checkpoints/private-fuji/brightness
node "$d/build.mjs" --color
(cd "$d" && node test.mjs --color && python3 edits_gallery.py --color && node verify.mjs --color)
```
