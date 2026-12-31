"""Private DR100 only. Estimate a source-to-Provia luminance curve from fit pairs."""
import json
from pathlib import Path
import numpy as np
from diagnose_private_ensemble import HERE, ROOT, OUT, checked

DEST = OUT.parent / 'brightness'
BINDING = 'f40ecb27f8925d5556a4bfe43e59b3ad4d5e4c26cd9803e81083cc7618605cd2'
# Denser near black. Endpoints guarantee black and white.
KNOTS = np.array([0,.005,.01,.02,.04,.06,.08,.10,.14,.20,.28,.40,.55,.70,.85,1.])


def luminance(rgb):
    return rgb @ np.array([.2126,.7152,.0722])


def fit():
    receipt = json.loads(checked(HERE/'diagnostics/dr100-support-study-pair-readiness.json',BINDING).read_text())
    if len(receipt['rows']) != 9:
        raise ValueError('Expected nine training pairs')
    curves, samples = [], []
    for row in receipt['rows']:
        x,y = [np.load(checked(ROOT/row[k]['file'],row[k]['sha256']),allow_pickle=False)
               for k in ('input','target')]
        u,v = luminance(x),luminance(y)
        samples.append((u[::4,::4],v[::4,::4]))
        good = (x.max(2)<.999) & (y.max(2)<.999) & (u>.002)
        for d in np.gradient(u):
            good &= abs(d)<.02
        curve = [0.]
        for k in KNOTS[1:-1]:
            mask = good & (abs(u-k)<.08*k)
            curve.append(k*np.median(v[mask]/u[mask]) if mask.sum()>=100 else np.nan)
        curves.append(curve+[1.])

    def combine(lines):
        valid = np.isfinite(lines).sum(axis=0)>=3
        return np.maximum.accumulate(np.interp(KNOTS,KNOTS[valid],np.nanmedian(np.array(lines)[:,valid],axis=0))).clip(0,1)
    errors = []
    for i,(u,v) in enumerate(samples):
        pred = np.interp(u,KNOTS,combine(curves[:i]+curves[i+1:]))
        errors.append([float(abs(u-v).mean()),float(abs(pred-v).mean())])
    curve = combine(curves)
    return dict(x=KNOTS.tolist(),y=curve.tolist(),within_session_luma_mae=errors)


def recolor(source, rgb, curve):
    # Preserve the model's RGB ratios, compressing chroma about gray at the gamut boundary.
    goal = np.interp(luminance(source),curve['x'],curve['y'])
    positive = np.maximum(rgb,0)
    light = luminance(positive)
    gain = goal/np.maximum(light,1e-6)
    spread = np.maximum(positive.max(2)-light,1e-6)
    scale = np.minimum(gain,(1-goal)/spread)
    return (goal[...,None]+(positive-light[...,None])*scale[...,None]).astype(np.float32)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    result = fit()
    print(result)
    (DEST/'curve.json').write_text(json.dumps(result,indent=2,allow_nan=False))
