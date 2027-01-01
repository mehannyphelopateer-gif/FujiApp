"""Three-way check against both earlier private DR100 renderers."""
from pathlib import Path
import json
import numpy as np
from private_dr100_detail import measure_detail,local_detail,summarize
from validate_private_perceptual import measure,prepare,pairs,HERE,DEST


def collect(folder,n):
    for i in range(n):
        blocks,count=local_detail(folder,i)
        yield dict(full=measure_detail(folder,i),matched=blocks,count=count,png=measure(folder,i))


def comparison(rows):
    by_metric={}
    for j,name in enumerate(('luminance','rgb','delta_e_00')[:rows.shape[2]]):
        earlier,guided,new=rows[:,:,j].T
        diff=new-np.minimum(earlier,guided)
        lost=guided>earlier+1e-8
        by_metric[name]=dict(earlier=earlier.mean(),guided=guided.mean(),balanced=new.mean(),
             improved=int((diff<-1e-8).sum()),tied=int((abs(diff)<=1e-8).sum()),
             worse=int((diff>1e-8).sum()),worst_loss=max(0.,diff.max()),
             old_losses=int(lost.sum()),recovered=int((lost&(diff<=1e-8)).sum()))
    return by_metric


def report(folder,data,dev):
    group='development' if dev else 'retrospective'
    n=12 if dev else 20
    scores=json.loads((folder/'scores.json').read_text())
    assert [r['i'] for r in scores]==list(range(15 if dev else 20))
    assert len(data)==n and all(r['count']>0 for r in data)
    png=np.asarray([r['png'] for r in data])
    linear=np.asarray([r['scores'][2:] for r in scores[:n]])
    assert png.shape==(n,3,3) and linear.shape==(n,3,2)
    assert np.isfinite(png).all() and np.isfinite(linear).all()
    if dev:
        for i in range(15):
            for j,slot in [(2,3),(3,4),(5,5)]:
                assert (folder/f'{i}-{j}.png').read_bytes()==(folder.parent/'guided-dev'/f'{i}-{slot}.png').read_bytes()
            if i>=12:
                assert (folder/f'{i}-3.png').read_bytes()==(folder/f'{i}-4.png').read_bytes()
        (folder/'display-color.json').write_text(json.dumps(png[:,:,2].tolist()))
    result=dict(count=n,controls=len(scores)-n,linear=comparison(linear),decoded_png=comparison(png),
                whole=summarize([r['full'] for r in data]),matched=summarize([r['matched'] for r in data]),
                blocks=sum(r['count'] for r in data))
    base=json.loads((HERE/f'diagnostics/private-dr100-guided-{group}.json').read_text())
    for domain in ('linear','decoded_png'):
        for key,v in result[domain].items():
            expected=base['accuracy'][domain][key]
            assert abs(v['earlier']-expected['previous'])<1e-8 and abs(v['guided']-expected['guided'])<1e-8
            assert v['old_losses']==expected['worse']
    for key,v in result['whole'].items():
        assert abs(v['before']-base['whole'][key]['after'])<1e-8
    return result


def check(r):
    errors=[domain+'/'+key for domain in ('linear','decoded_png') for key,v in r[domain].items() if v['worse']]
    errors.extend(k for k in ('light_1','light_2','color_1','color_2') if r['whole'][k]['higher'])
    if errors:
        raise SystemExit('Regressions in '+', '.join(errors))


if __name__=='__main__':
    import tempfile,argparse
    from contextlib import nullcontext
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['development','retrospective'])
    dev=parser.parse_args().group=='development'
    workspace=nullcontext(DEST.parent/'relight-dev') if dev else tempfile.TemporaryDirectory(dir=DEST.parent)
    with workspace as tmp:
        folder=Path(tmp).resolve()
        folder.mkdir(exist_ok=True)
        if not dev:
            pairs(folder)
        prepare(folder,dev,direct=True,perceptual=True,denoise=True,detail=True,relight=True)
        r=report(folder,list(collect(folder,12 if dev else 20)),dev)
        print(json.dumps(r,indent=2,allow_nan=False))
        check(r)
