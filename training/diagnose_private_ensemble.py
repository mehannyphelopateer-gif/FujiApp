"""Development-only inference. Equal linear average of the three existing routed models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import fjlrg_v2 as v
import fjnrgb_profile as p
from color_metrics import linear_srgb_to_lab, ciede2000

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = HERE / 'checkpoints/dr100-independent-validation'
OUT = HERE / 'checkpoints/private-fuji/ensemble'
SEEDS = (42, 43, 44)
PARENT = 'd416942f282ec8d1fbe65fad6ad6a4e3c30d612d7938cc6052bc364885b018d0'
GRAPHS = {
    'G': ['92c818667bd7c6754902ec2762595b3cedcb50cbad1cc5bcd83dbe5de4768970',
          'ad75a4b422ce3c7dfea2ba8b5434e10c8302c4a2098b98e62c2e22ec77f94f3c',
          '70b6cb884ee76c897fca7f2718c4b86fe7aa42c761f9fe65d263fb83a779288a'],
    'neutral': ['829a3f987da58e1c4b7e07dd2e1e566759cbb330cea850068ef604a4ddd47f9f',
                '16c5da218a3a291e3da77773aa11db1a9e4eb8f4ac82a5fafc8ab42e7891dd3e',
                'fe5ae2cbbc9d1fbda018180beb8c18c9c6c91a00854407d5742fd249454ed115']}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Changed {path.name}')
    return path


def development():
    doc = json.loads(checked(HERE/'diagnostics/neutral-wb-study-manifest.json', PARENT).read_text())
    rows = [r for r in doc['scenes'] if r['role'] == 'development']
    if len(rows) != 116 or len({r['name'] for r in rows}) != 116:
        raise ValueError('Development roster changed')
    return rows


def session(seed, arm):
    path = MODELS / (f'runtime-parity/seed{seed}-G/seed{seed}-G.onnx' if arm == 'G'
                     else f'final-heldout-runtime-parity/seed{seed}-neutral/treated.onnx')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(checked(path, GRAPHS[arm][seed-42])), opts,
                                providers=['CPUExecutionProvider'])


def pair(row, arm):
    if row['role'] != 'development':
        raise ValueError('Only development inputs permitted')
    spec = row['inputs'][arm]
    path = checked(ROOT/spec['path'], spec['sha256'])
    checked(Path(str(path)+'.json'), spec['sidecar_sha256'])
    kw = dict(expected_source_sha256=spec['source_raf_sha256'], expected_wasm_sha256=spec['wasm_sha256'])
    f = (p.load(path, **kw) if spec['kind'] == 'P'
         else v.load_fjlrg_v2(path, expected_contract=spec['contract'], **kw))
    x = f.to_unit_float32()
    y = np.load(checked(ROOT/row['target_path'], row['npy_sha256']), allow_pickle=False)
    if (spec['kind'] != ('G' if arm == 'G' else row['neutral_kind'])
            or f.provenance['capture_dynamic_range'] != row['captureDynamicRange']
            or x.shape != y.shape or [f.width, f.height] != row['fjlrg_wh']
            or not np.isfinite(y).all()):
        raise ValueError('Unmatched development pair')
    return x, y


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = development()
    panels = {}
    for dr, k in [(100,'G'), (200,'G'), (400,'W'), (400,'P')]:
        group = [r for r in rows if (r['captureDynamicRange'], r['neutral_kind']) == (dr, k)]
        for r in (group[0], group[-1]):
            panels[r['name']] = len(panels)
    models = {(s,a): session(s,a) for s in SEEDS for a in GRAPHS}
    scores = {(s,a): json.loads((HERE/f'runs/dr100-support-study-seed{s}-{a}-eval.json').read_text())['development']
              for s,a in models}
    result = {}
    for i,r in enumerate(rows):
        arm = 'G' if r['neutral_kind'] == 'G' else 'neutral'
        x,y = pair(r, arm)
        feeds = dict(linear_rgb=np.ascontiguousarray(x.transpose(2,0,1)[None]),
                     capture_dr_condition=np.array([[np.log2(r['captureDynamicRange']/100)/2]], dtype=np.float32))
        pred = np.zeros_like(y)
        checks = []
        for s in SEEDS:
            z = models[s,arm].run(['corrected_linear_rgb'], feeds)[0][0].transpose(1,2,0)
            err = abs(float(np.mean(abs(z-y), dtype=np.float64))-scores[s,arm][r['name']]['linear_l1_unclamped'])
            if not np.isfinite(err) or err > 1e-5:
                raise ValueError(f'Endpoint parity at row {i}: {err}')
            checks.append(err)
            pred += z
        pred /= 3
        if r['name'] in panels:
            np.save(OUT/f"panel-{panels[r['name']]}.npy", pred)
        de = ciede2000(linear_srgb_to_lab(pred), linear_srgb_to_lab(y))
        result[r['name']] = dict(mean_dE00=float(de.mean()), p95_dE00=float(np.percentile(de,95)),
                                 linear_l1_unclamped=float(np.mean(abs(pred-y), dtype=np.float64)),
                                 max_replay_error=max(checks))
        (OUT/'scores.json').write_text(json.dumps(result, allow_nan=False))
        if i%10 == 0 or i == 115:
            print(i+1, flush=True)


if __name__ == '__main__':
    run()
