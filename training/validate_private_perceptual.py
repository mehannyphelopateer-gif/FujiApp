"""Private color check. Compare against both the pre-radial and response previews."""
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from color_metrics import linear_srgb_to_lab,ciede2000
from validate_private_radial import prepare,pairs,decode,DEST,HERE


def measure(folder,i):
    ref=decode(folder/f'{i}-5.png')
    lab=linear_srgb_to_lab(ref)
    result=[]
    for j in (2,3,4):
        x=decode(folder/f'{i}-{j}.png')
        assert x.shape==ref.shape
        diff=x-ref
        result.append([abs(diff @ np.array([.2126,.7152,.0722])).mean(),
                       abs(diff).mean(),ciede2000(linear_srgb_to_lab(x),lab).mean()])
    return result


def compare(data):
    assert np.isfinite(data).all()
    out={}
    for j,key in enumerate(['luminance','rgb','delta_e_00'][:data.shape[2]]):
        older,baseline,current=data[:,:,j].T
        def paired(reference):
            d=current-reference
            return dict(better=int((d < -1e-8).sum()),tied=int((abs(d)<=1e-8).sum()),
                        worse=int((d>1e-8).sum()),worst_loss=float(max(0,d.max())))
        losses=baseline>older+1e-8
        out[key]=dict(automatic=float(older.mean()),response=float(baseline.mean()),
                      perceptual=float(current.mean()),vs_response=paired(baseline),
                      vs_automatic=paired(older),vs_best=paired(np.minimum(older,baseline)),
                      original_regressions=int(losses.sum()),
                      recovered=int((losses&(current<=older+1e-8)).sum()))
    return out


def report(folder,dev,png):
    rows=json.loads((folder/'scores.json').read_text())
    group='development' if dev else 'retrospective'
    n=12 if dev else 20
    assert [r['i'] for r in rows]==list(range(15 if dev else 20))
    assert len(png)==n
    if dev:
        for i in range(15):
            for j,slot in [(2,3),(3,4),(5,5)]:
                assert (folder/f'{i}-{j}.png').read_bytes()==(DEST.parent/'response-dev'/f'{i}-{slot}.png').read_bytes()
            if i>=n:
                assert (folder/f'{i}-3.png').read_bytes()==(folder/f'{i}-4.png').read_bytes()
    previous=json.loads((HERE/f'diagnostics/private-dr100-response-{group}.json').read_text())
    scores=np.array([r['scores'] for r in rows[:n]])
    assert scores.shape==(n,5,2)
    result=dict(count=n,unchanged_controls=3 if dev else 0,
                linear=compare(scores[:,2:]),decoded_png=compare(np.asarray(png)))
    for domain in ('linear','decoded_png'):
        for key,stats in result[domain].items():
            ref=previous[domain][key]
            assert abs(stats['response']-ref['current'])<1e-8
            assert abs(stats['automatic']-ref['previous'])<1e-8
            assert stats['original_regressions']==ref['vs_previous']['worse']
    if dev:
        (folder/'display-color.json').write_text(json.dumps(np.asarray(png)[:,:,2].tolist(),allow_nan=False))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=('development','retrospective'))
    variant=parser.add_mutually_exclusive_group()
    variant.add_argument('--aligned',action='store_true')
    variant.add_argument('--denoise',action='store_true')
    args=parser.parse_args()
    dev=args.group=='development'
    name='denoise' if args.denoise else 'aligned' if args.aligned else 'perceptual'
    workspace=nullcontext(DEST.parent/(name+'-dev')) if dev else tempfile.TemporaryDirectory(dir=DEST.parent)
    with workspace as tmp:
        folder=Path(tmp).resolve()
        folder.mkdir(exist_ok=True)
        if not dev:
            pairs(folder)
        prepare(folder,dev,direct=True,perceptual=True,aligned=args.aligned,denoise=args.denoise)
        result=report(folder,dev,[measure(folder,i) for i in range(12 if dev else 20)])
        print(json.dumps(result,indent=2,allow_nan=False))
        if any(r['vs_best']['worse'] for k in ('linear','decoded_png') for r in result[k].values()):
            raise SystemExit('At least one regression remains')
