"""Compare paired development scores. Only aggregate results leave the local workspace."""
import json
from statistics import mean, median

from diagnose_private_ensemble import HERE, OUT, ROOT, SEEDS, checked, development

KEYS = ('mean_dE00','p95_dE00','linear_l1_unclamped')


def run():
    rows = development()
    names = [x['name'] for x in rows]
    backup = ROOT/'calibration-input/phase4-corpus-manifest.backup-2026-11-13-pre-dr.json'
    historical = json.loads(checked(backup, '7d3b2d535ee28adbd66353bdb1ad21669a72dc41906ed63d7d3384d8afd38c10').read_text())
    roster = {(r['name'],r['shoot'],r['sessionIndex']) for r in historical['tiers']['train']['scenes']}
    if not all((r['name'],r['shoot'],r['session']) in roster for r in rows):
        raise ValueError('Recheck Round 11 overlap')
    scores = {'R11': json.loads((HERE/'runs/provia-color-r11-dev-ep0.json').read_text())['per_scene']}
    def load(prefix):
        data = json.loads((HERE/f'runs/{prefix}-eval.json').read_text())
        if 'development' in data:
            return data['development']
        return {n:v['metrics'] for n,v in data['scenes'].items() if v['role']=='development'}
    for seed in SEEDS:
        for label, prefix in [('legacy','matched-gamma-seed{}-legacy'),('linear','matched-gamma-seed{}-linear'),
                              ('G','neutral-wb-study-seed{}-G'),('neutral','neutral-wb-study-seed{}-neutral'),
                              ('supG','dr100-support-study-seed{}-G'),('supN','dr100-support-study-seed{}-neutral')]:
            scores[label+str(seed)] = load(prefix.format(seed))
        for label,g,neutral in [('before','G','neutral'),('new','supG','supN')]:
            scores[label+str(seed)] = {r['name']:scores[(g if r['neutral_kind']=='G' else neutral)+str(seed)][r['name']] for r in rows}
    ens = json.loads((OUT/'scores.json').read_text())
    scores['average'] = ens
    base = json.loads((OUT/'baseline.json').read_text())
    alternatives = json.loads((OUT/'identity.json').read_text())
    if set(base) != set(names) or set(alternatives) != {r['name'] for r in rows if r['neutral_kind']=='G'}:
        raise ValueError('Missing baseline or identity score')
    for variant in ('neutral','pooled'):
        scores[variant] = {n:alternatives[n][variant] if n in alternatives else ens[n] for n in names}
    for data in scores.values():
        if set(data)!=set(names):
            raise ValueError('Mismatched development cases')
    groups = {'all':names, 'gallery':[]}
    for dr,k in [(100,'G'),(200,'G'),(400,'W'),(400,'P')]:
        group = [r['name'] for r in rows if (r['captureDynamicRange'],r['neutral_kind'])==(dr,k)]
        groups[f'{dr}{k}'] = group
        groups['gallery'] += [group[0], group[-1]]
    groups['other108'] = [n for n in names if n not in groups['gallery']]
    for session in (7,12,14):
        groups[f'session{session}'] = [r['name'] for r in rows if r['session']==session]
    result = {}
    for group,ids in groups.items():
        def stats(label, data):
            out = {}
            if label != 'R11' and not label.startswith('legacy'):
                out['regressions_vs_as_shot'] = sum(data[n]['linear_l1_unclamped']>base[n] for n in ids)
            for k in KEYS:
                values = [data[n][k] for n in ids]
                delta = [data[n][k]-scores['new42'][n][k] for n in ids]
                out[k] = dict(mean=mean(values),median=median(values),wins_vs_new42=sum(x<0 for x in delta),
                              worst_increase_vs_new42=max(delta),best_change_vs_new42=min(delta))
            return out
        result[group] = {'count':len(ids),'scores':{label:stats(label, data) for label,data in scores.items()}}
    print('group, n, means of scene Delta E')
    for group,summary in result.items():
        print(group,summary['count'],*(f"{label}={v['mean_dE00']['mean']:.3f}" for label,v in summary['scores'].items()
                                      if label in ('R11','new42','new43','new44','average','neutral','pooled')))
    for label in ('legacy','linear','G','neutral','before','supG','supN','new'):
        print(label,*(round(mean(scores[label+str(s)][n]['mean_dE00'] for s in SEEDS for n in groups[group]),3)
                      for group in ('all','100G','200G','400W','400P')))
    result['max_replay_error'] = max(x['max_replay_error'] for x in ens.values())
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['all']['scores']['average'])


if __name__ == '__main__':
    run()
