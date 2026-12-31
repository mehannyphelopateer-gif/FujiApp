"""Exploratory zero-shift alternative on identical G bytes. Reuse DR400 scores unchanged."""
import json
import numpy as np
from diagnose_private_ensemble import (HERE, OUT, GRAPHS, SEEDS, session, development, pair,
                                       linear_srgb_to_lab, ciede2000)


def run():
    rows = [r for r in development() if r['neutral_kind']=='G']
    if len(rows)!=37 or any(r['inputs']['G']['sha256']!=r['inputs']['neutral']['sha256'] for r in rows):
        raise ValueError('Expected identical zero-shift inputs')
    models = {(s,a):session(s,a) for s in SEEDS for a in GRAPHS}
    scores = {(s,a):json.loads((HERE/f'runs/dr100-support-study-seed{s}-{a}-eval.json').read_text())['development']
              for s,a in models}
    panels = {}
    for dr in (100,200):
        group = [r for r in rows if r['captureDynamicRange']==dr]
        for r in (group[0],group[-1]):
            panels[r['name']] = len(panels)
    result = {}
    for i,r in enumerate(rows):
        x,y = pair(r,'G')
        feeds = dict(linear_rgb=np.ascontiguousarray(x.transpose(2,0,1)[None]),
                     capture_dr_condition=np.array([[np.log2(r['captureDynamicRange']/100)/2]],dtype=np.float32))
        predictions = {}
        for a in GRAPHS:
            pred = np.zeros_like(y)
            for s in SEEDS:
                z = models[s,a].run(['corrected_linear_rgb'],feeds)[0][0].transpose(1,2,0)
                error = abs(float(np.mean(abs(z-y),dtype=np.float64))-scores[s,a][r['name']]['linear_l1_unclamped'])
                if not np.isfinite(error) or error>1e-5:
                    raise ValueError('Replay mismatch')
                pred += z
            predictions[a] = pred/3
        target = linear_srgb_to_lab(y)
        result[r['name']] = {}
        for key,pred in [('neutral',predictions['neutral']),('pooled',(predictions['neutral']+predictions['G'])/2)]:
            if r['name'] in panels:
                np.save(OUT/f"{key}-{panels[r['name']]}.npy",pred)
            de = ciede2000(linear_srgb_to_lab(pred),target)
            result[r['name']][key] = dict(mean_dE00=float(de.mean()),p95_dE00=float(np.percentile(de,95)),
                                          linear_l1_unclamped=float(np.mean(abs(pred-y),dtype=np.float64)))
        (OUT/'identity.json').write_text(json.dumps(result,allow_nan=False))
        if i%5==0 or i==36:
            print(i+1,flush=True)


if __name__=='__main__':
    run()
