"""Source geometry and paired private DR100 edge checks."""
import json
from pathlib import Path

import numpy as np
from diagnose_private_ensemble import development,checked,ROOT,HERE
from validate_private_color import prior,DEST


def native_sizes(dev):
    if dev:
        rows=[r for r in development() if r['captureDynamicRange']==100 and r['neutral_kind']=='G']
        sources=[(Path(str(ROOT/r['inputs']['G']['path'])+'.json'),r['inputs']['G']['sidecar_sha256'],
                  r['inputs']['G']['source_raf_sha256']) for r in rows]
    else:
        rows=prior.metadata()[2]['rows']
        receipt=prior.S.read_committed(prior.INPUT_PROOF)
        proof=json.loads(checked(prior.PRIVATE_INPUT_PROOF,receipt['local_input_proof_sha256']).read_text())
        by_id={r['case_id']:r for r in proof['rows']}
        sources=[(prior.V.sidecar_path(prior.input_folder(r)/'G.fjlrg'),by_id[r['case_id']]['G_sidecar_sha256'],
                  r['raf_sha256']) for r in rows]
    sizes=[]
    for path,digest,source in sources:
        side=json.loads(checked(path,digest).read_text())
        assert side['source_raf_sha256']==source
        sizes.append(side['decoded_native_size'])
    assert len(sizes)==(12 if dev else 20)
    return sizes+([[],[],[]] if dev else [])


def collect(folder,n):
    from private_dr100_detail import measure_detail,local_detail
    from validate_private_perceptual import measure
    for i in range(n):
        blocks,count=local_detail(folder,i)
        yield dict(full=measure_detail(folder,i,(2,3,4)),matched=blocks,count=count,png=measure(folder,i))


def report(folder,data,dev,regions=False):
    from private_dr100_detail import summarize
    from private_dr100_relight import comparison
    group='development' if dev else 'retrospective'
    baseline='edges' if regions else 'relight'
    n=12 if dev else 20
    scores=json.loads((folder/'scores.json').read_text())
    assert [r['i'] for r in scores]==list(range(15 if dev else 20))
    assert len(data)==n and all(r['count']>0 and len(r['full'])==3 for r in data)
    png=np.asarray([r['png'] for r in data])
    linear=np.asarray([r['scores'][2:] for r in scores[:n]])
    assert png.shape==(n,3,3) and linear.shape==(n,3,2)
    assert np.isfinite(png).all() and np.isfinite(linear).all()
    if dev:
        for i in range(15):
            for j,slot in [(2,3),(3,4),(5,5)]:
                assert (folder/f'{i}-{j}.png').read_bytes()==(folder.parent/f'{baseline}-dev'/f'{i}-{slot}.png').read_bytes()
            if i>=12:
                assert (folder/f'{i}-3.png').read_bytes()==(folder/f'{i}-4.png').read_bytes()
        (folder/'display-color.json').write_text(json.dumps(png[:,:,2].tolist()))
    base=json.loads((HERE/f'diagnostics/private-dr100-{baseline}-{group}.json').read_text())
    def paired(matrix):
        metrics=comparison(matrix)
        for v in metrics.values():
            if regions:
                v['preview_detail']=v.pop('balanced')
                v['registered']=v.pop('guided')
                v['balanced']=v.pop('earlier')
            else:
                v['registered']=v.pop('balanced')
                v['balanced']=v.pop('guided')
                v['guided']=v.pop('earlier')
        return metrics
    result=dict(count=n,controls=len(scores)-n,linear=paired(linear),decoded_png=paired(png),
                whole=summarize([r['full'][1:] for r in data]),
                matched=summarize([r['matched'] for r in data]),blocks=sum(r['count'] for r in data))
    for domain in ('linear','decoded_png'):
        for key,v in result[domain].items():
            for previous in (('balanced','registered') if regions else ('guided','balanced')):
                assert abs(v[previous]-base[domain][key][previous])<1e-8
    for key,stats in result['whole'].items():
        assert abs(stats['before']-base['whole'][key]['after'])<1e-8
        if key.endswith('projection'):
            continue
        old,prior,new=np.array([[x[key] for x in r['full']] for r in data]).T
        assert abs(old.mean()-base['whole'][key]['before'])<1e-8
        lost=prior>old+1e-8
        assert int(lost.sum())==base['whole'][key]['higher']
        stats.update(old_losses=int(lost.sum()),recovered=int((lost&(new<=old+1e-8)).sum()),
                     worse_than_best=int((new>np.minimum(old,prior)+1e-8).sum()))
    result['audit']=audit_summary([edge_audit(folder,i,regions) for i in range(n)])
    if regions:
        for key in ('tiles','strong_pixels','better_tiles','worse_tiles'):
            assert result['audit']['prior_'+key if key.endswith('_tiles') else key]==base['audit'][key]
        result['maps']=sum(bool(x) for x in json.loads((folder/'geometry.json').read_text()))
    assert result['audit']['blocks']==result['blocks']
    return result


def check(r):
    from private_dr100_relight import check as check_accuracy
    check_accuracy(r)
    missed=[k for k,v in r['whole'].items() if v.get('worse_than_best',0)]
    if missed:
        raise SystemExit('Spatial regressions in '+', '.join(missed))
    audit=r.get('audit',{})
    if audit.get('worse_than_best',0):
        raise SystemExit(f"{audit['worse_than_best']} tiles still regress against at least one baseline")


def edge_audit(folder,i,regions=False):
    """Keep the same camera patches. Test fixed canvas and re-matched coordinates."""
    from private_dr100_detail import read,grad,cv2
    ref,old,new=[read(folder/f'{i}-{j}.png') for j in (5,3,4)]
    g=grad(ref[:,:,0])
    energy=(g*g).sum(0)
    strong=energy>=max(1,np.percentile(energy,90))
    errors=[np.sqrt((grad(x[:,:,0]-ref[:,:,0])**2).sum(0)) for x in (old,new)]
    difference=errors[1]-errors[0]
    if regions:
        balanced=read(folder/f'{i}-2.png')
        baseline=np.sqrt((grad(balanced[:,:,0]-ref[:,:,0])**2).sum(0))
        previous_delta=errors[0]-baseline
        current_delta=errors[1]-baseline
        paired=[]
    n=48
    def band(a):
        return a-cv2.GaussianBlur(a,(0,0),1.25)
    target,a,b=map(band,(ref,old,new))
    h,w=strong.shape
    results=[]
    tile_errors=[]
    for y in range(4,h-n-4,n):
        for x in range(4,w-n-4,n):
            roi=np.s_[y:y+n,x:x+n]
            mask=strong[roi]
            if mask.sum()>=32:
                tile_errors.append(difference[roi][mask].mean(dtype=float))
                if regions:
                    paired.append([z[roi][mask].mean(dtype=float) for z in (previous_delta,current_delta)])
            block=target[roi]
            if block[:,:,0].std()<1:
                continue
            def match(frame):
                search=frame[y-4:y+n+4,x-4:x+n+4]
                score=cv2.matchTemplate(search[:,:,0],block[:,:,0],cv2.TM_CCORR_NORMED)
                _,peak,_,(u,v)=cv2.minMaxLoc(score)
                return search[v:v+n,u:u+n],peak>=.8 and u not in (0,8) and v not in (0,8)
            previous,keep=match(a)
            if not keep:
                continue
            current,_=match(b)
            results.append([np.abs(z-block).mean(axis=(0,1),dtype=float)
                            for z in (a[roi],b[roi],previous,current)])
    v=np.array(results).mean(0)
    tiles=np.asarray(tile_errors)
    counts=tile_transitions(paired) if regions else {}
    return dict(**counts,blocks=len(results),tiles=len(tiles),better_tiles=int((tiles<-1e-8).sum()),
                worse_tiles=int((tiles>1e-8).sum()),strong_pixels=int(strong.sum()),
                better_pixels=int((difference[strong]<-1e-8).sum()),
                worse_pixels=int((difference[strong]>1e-8).sum()),
                errors=[dict(light=z[0],color=z[1:].mean()) for z in v])


def tile_transitions(pairs):
    old,new=np.asarray(pairs).T
    assert np.isfinite([old,new]).all()
    lost=old>1e-8
    now=new>1e-8
    return dict(prior_better_tiles=int((old<-1e-8).sum()),prior_worse_tiles=int(lost.sum()),
                recovered=int((lost&~now).sum()),remaining=int((lost&now).sum()),
                new_losses=int((~lost&now).sum()),total_losses=int(now.sum()),
                better_than_balanced=int((new<-1e-8).sum()),
                worse_than_best=int((new>np.minimum(0,old)+1e-8).sum()))


def audit_summary(rows):
    from private_dr100_detail import summarize
    result={k:sum(r[k] for r in rows) for k in rows[0] if k!='errors'}
    for k,j in [('same_canvas',0),('independent_matches',2)]:
        result[k]=summarize([r['errors'][j:j+2] for r in rows])
    return result


if __name__=='__main__':
    import tempfile,argparse
    from contextlib import nullcontext
    from validate_private_radial import prepare,pairs
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['development','retrospective'])
    parser.add_argument('--regions',action='store_true')
    args=parser.parse_args()
    dev=args.group=='development'
    workspace=nullcontext(DEST.parent/('regions-dev' if args.regions else 'edges-dev')) if dev else tempfile.TemporaryDirectory(dir=DEST.parent)
    with workspace as tmp:
        folder=Path(tmp).resolve()
        folder.mkdir(exist_ok=True)
        if not dev:
            pairs(folder)
        prepare(folder,dev,direct=True,perceptual=True,denoise=True,detail=True,relight=True,edges=True,regions=args.regions)
        r=report(folder,list(collect(folder,12 if dev else 20)),dev,args.regions)
        print(json.dumps(r,indent=2,allow_nan=False))
        check(r)
