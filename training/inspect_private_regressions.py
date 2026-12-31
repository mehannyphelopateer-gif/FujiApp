"""Inspect every as-shot L1 regression of the neutral average without changing its outputs."""
import json
import numpy as np
from PIL import Image
from diagnose_private_ensemble import OUT, SEEDS, session, pair, development, linear_srgb_to_lab, ciede2000


def run():
    baseline = json.loads((OUT/'baseline.json').read_text())
    routed = json.loads((OUT/'scores.json').read_text())
    same = json.loads((OUT/'identity.json').read_text())
    models = [session(seed, 'neutral') for seed in SEEDS]
    cases = []
    for row in development():
        n = row['name']
        score = same[n]['neutral'] if n in same else routed[n]
        if score['linear_l1_unclamped'] <= baseline[n]:
            continue
        raw, y = pair(row, 'G')
        x, _ = pair(row, 'neutral')
        feeds = dict(linear_rgb=np.ascontiguousarray(x.transpose(2,0,1)[None]),
                     capture_dr_condition=np.array([[np.log2(row['captureDynamicRange']/100)/2]],dtype=np.float32))
        outputs = [model.run(['corrected_linear_rgb'],feeds)[0][0].transpose(1,2,0) for model in models]
        pred = sum(outputs)/3
        if abs(np.mean(abs(pred-y),dtype=np.float64)-score['linear_l1_unclamped'])>1e-6:
            raise ValueError('Replay failed')
        ref = linear_srgb_to_lab(y)
        light = ref[...,0]
        bands = [light<25, (light>=25)&(light<75),light>=75]
        result = {'DR':row['captureDynamicRange'],'band_fractions':[float(m.mean()) for m in bands],
                  'member_L1':[float(abs(z-y).mean()) for z in outputs]}
        for key,z in [('as-shot',raw),('average',pred),('reference',y)]:
            diff = z-y
            result[key] = dict(de=float(ciede2000(linear_srgb_to_lab(z),ref).mean()),
                               l1=float(abs(diff).mean()),bias=float(diff.mean()),
                               contributions=[float((abs(diff).mean(2)*m).mean()) for m in bands])
            v = z.clip(0,1).astype(np.float64)
            rgb = np.rint(np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)*255).astype(np.uint8)
            Image.fromarray(rgb).save(OUT/f'case-{len(cases)}-{key}.png',compress_level=2)
        cases.append(result)
    print(json.dumps(cases,allow_nan=False))
    (OUT/'regressions.json').write_text(json.dumps(cases,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
