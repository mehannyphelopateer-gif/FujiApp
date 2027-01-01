# Private DR100 radial correction

## Source response calibration

The second experiment estimates brightness response and lens shading together. It uses a continuous piecewise linear basis over the 16 existing luminance knots, radius-dependent gains, source chroma and the previous automatic preview. A common matrix of 51 terms per channel predicts a residual relative to the source. The matrix is fitted by robust ridge regression on a regular grid sampled every 12 pixels in each of the same nine fit pairs. Both private builds used the same response file with SHA-256 `3773d91388a2397ce9cd6a2828850ec620627c3fbc6d22720aebffd267a475ef`. The private app never reads a saved edit or reference to choose the output.

All [12 development photos](../diagnostics/private-dr100-response-development.json) improved in brightness and RGB against both baselines before and after PNG encoding. Individual PNG ΔE00 also improved on all 12. The DR200 and DR400 controls remained byte-identical. Photo 1 reached .005923 luminance MAE and .013665 RGB L1. The development gallery is in `checkpoints/private-fuji/response-dev/Calibration.html`.

The [20-photo historical comparison](../diagnostics/private-dr100-response-retrospective.json) found lower brightness and RGB errors than both baselines on all 20 photos, also after PNG encoding. Mean linear brightness error went from .015995 to .010336 and mean RGB error from .020447 to .013366 versus the previous automatic version. Mean PNG ΔE00 decreased from 4.166 to 3.573, but six individual values increased versus the previous automatic preview (maximum +.682). All 20 improved on this measure against neural.

These are retrospective experiments. The aggregate result of the first attempt motivated further development. We compared source response formulas and regularization on the development samples and fitted the coefficients solely on the nine fit pairs. The historical photos were used again to check whether the requested regressions were resolved. They are no longer independent evidence for this engineering decision. No protected image or individual score is included in the repository. Neither experiment changes the public app.

## First experiment with an output-only correction

The [first historical comparison](../diagnostics/private-dr100-radial-retrospective.json) corrected the original one brightness and two RGB regressions, but a different photo became worse on both measures. This missed the user's requirement. The first experiment remains available for reproducibility.


On both development and fit samples the previous automatic preview tended to be too bright in the center and too dark near the edges. A shared smooth color transform uses linear RGB, luminance, channel differences from gray and squared distance from the optical center. This compensates for a spatial pattern without assuming its physical cause. The transform uses the same 25 terms per channel on every DR100 G frame, leaves neutral black and white fixed and clips results to display gamut. Other capture modes bypass it. No filenames, per-photo coefficients, camera references or saved edits enter prediction.

We compared candidate formulas on subsamples of the nine fit scenes and twelve already tuned development scenes, including reversing which outing supplied calibration samples. The chosen formula reduced average brightness and RGB error in both directions. In the reverse direction some individual errors rose. Both directions share the preexisting tone curve from the nine fit scenes, so the exercise is exploratory. Only the nine fit pairs supplied the final coefficients. Five iterations of robust ridge regression downweight large residuals at misaligned edges. The two app runs used identical coefficient bytes (SHA-256 `af9307777bbcf56e0a0d04f0a9d267df5914ff797e483056aac2caee10708303`).

The private app starts with the renderer at `4949a2a`. It computes the previous automatic preview and applies the new calibration before reading the Fuji reference. WebGPU supplies all three neutral predictions. We compare each photo separately against both the earlier automatic preview and the neural average, with the [previous metric definitions](private-dr100-retrospective.md). Matching the better score of the two on each metric prevents a large average improvement from hiding a lost gain. Perceptual differences are checked separately on decoded PNGs.

## First experiment on development photos

[Development results](../diagnostics/private-dr100-radial-development.json) cover all 12 DR100 photos plus three controls. All 12 beat both baselines for brightness and RGB in linear light and after PNG encoding. Mean linear brightness error fell from .020970 to .015354 and mean RGB error fell from .027915 to .017831. Photo 1 improved to .008954 and .013588 respectively. All prior preview PNGs matched the previous run byte for byte. All three DR200/400 controls stayed identical. Mean PNG ΔE00 improved from 4.223 to 3.235, with two individual increases versus the previous automatic preview (maximum +.227).

## Reproduction

With the existing local model exports, brightness fixtures and previous color gallery in place, run from training.

```sh
python3 private_dr100_radial.py
node --experimental-strip-types --test private-dr100/test-exposure.mjs private-dr100/test-radial.mjs
python3 validate_private_radial.py development --response
node private-dr100/radial-gallery.mjs --response
python3 validate_private_radial.py retrospective --response
```

Omit `--response` for the first experiment. The gallery uses development photos only. The retrospective replay uses temporary local files and prints aggregate metrics. The 20 historical examples have been evaluated before. They did not supply calibration coefficients and cannot establish performance on new shoots. No public app change is included.
