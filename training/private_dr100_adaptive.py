"""Development-only comparison against the existing DR100 source-color curve."""
import json
import numpy as np

from diagnose_private_ensemble import SEEDS, session, linear_srgb_to_lab
from private_dr100_tone import DEST, luminance, recolor
from verify_private_dr100_tone import measure


def weight(disagreement, curve):
    """A frame-wide smooth fade, using the largest within-outing curve error as scale."""
    scale = max(err for _, err in curve['within_session_luma_mae'])
    if not np.isfinite(disagreement) or not 0 < scale < 1:
        raise ValueError('Invalid luminance scale')
    t = np.clip(disagreement / scale - .5, 0., 1.)
    return float((1 - t*t*(3 - 2*t)) / 3)


def adjust(raw, model, curve):
    u = luminance(raw)
    base = np.interp(u, curve['x'], curve['y'])
    neural = luminance(model)
    # Detect exposure overshoot before display clipping can hide it.
    w = weight(np.mean(abs(neural - base)), curve)
    if w == 0:
        return recolor(raw, raw, curve), w
    goal = base + w * (neural.clip(0, 1) - base)
    gain = goal / np.maximum(u, 1e-6)
    room = (1 - goal) / np.maximum(raw.max(2) - u, 1e-6)
    rgb = goal[..., None] + (raw - u[..., None]) * np.minimum(gain, room)[..., None]
    return rgb.astype(np.float32), w


def run():
    curve = json.loads((DEST/'curve.json').read_text())
    previous = json.loads((DEST/'native.json').read_text())
    cases = json.loads((DEST/'cases.json').read_text())
    models = [session(seed, 'neutral') for seed in SEEDS]
    results = []
    for case in cases:
        i, dr = case['i'], case['dr']
        def load(key):
            path = DEST/f'fixtures/{i}-{key}.bin'
            return np.fromfile(path, dtype='<f4').reshape(3, case['height'], case['width'])
        x = load('input')
        feeds = dict(linear_rgb=x[None], capture_dr_condition=np.array([[np.log2(dr/100)/2]], dtype=np.float32))
        pred = (sum(m.run(['corrected_linear_rgb'], feeds)[0][0] for m in models)/3).transpose(1,2,0)
        raw = x.transpose(1,2,0)
        if dr == 100 and case['kind']=='G':
            adjusted, w = adjust(raw, pred, curve)
            old = recolor(raw, raw, curve)
        else:
            adjusted, old, w = pred, pred, 0.
        y = load('target').transpose(1,2,0)
        lab = linear_srgb_to_lab(y)
        before = measure(old, y, lab)
        after = measure(adjusted, y, lab)
        if abs(before['l1'] - previous[i].get('plain',previous[i]['old'])['l1']) > 1e-6:
            raise ValueError('Previous result changed')
        results.append(dict(i=i, dr=dr, weight=w, before=before, after=after,
                            same=np.array_equal(old,adjusted)))
        print(i+1, round(w,4), before['luma'], after['luma'], flush=True)
    (DEST/'adaptive-native.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__ == '__main__':
    run()
