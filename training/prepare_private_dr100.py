"""Stage an isolated, unshipped private app comparison from development inputs only."""
import json
from shutil import copyfile

from diagnose_private_ensemble import HERE, ROOT, MODELS, GRAPHS, checked, development, pair
from private_dr100_tone import DEST


def prepare():
    (DEST/'fixtures').mkdir(parents=True, exist_ok=True)
    for source in (HERE/'private-dr100').iterdir():
        if source.is_file() and not source.name.startswith('.'):
            copyfile(source, DEST/source.name)
    template = (ROOT/'src/lib/raw/round11Processor.ts').read_text()
    for seed, digest in enumerate(GRAPHS['neutral'],42):
        graph = checked(MODELS/f'final-heldout-runtime-parity/seed{seed}-neutral/treated.onnx',digest)
        copyfile(graph,DEST/f'm{seed}.onnx')
        code = template.replace('../../../training/exports/round11/round11-seed42.onnx',f'./m{seed}.onnx')
        code = code.replace('5f155bbf83a1e112756a3c4a96554a9f87053de58dd68bb54d32e6d6f0fd264d',digest)
        if digest not in code or f'./m{seed}.onnx' not in code:
            raise ValueError('Processor template changed')
        (DEST/f'm{seed}.ts').write_text(code)
    rows = development()
    cases = []
    for dr,k in [(100,'G'),(200,'G'),(400,'P'),(400,'W')]:
        group = [r for r in rows if r['captureDynamicRange']==dr and r['neutral_kind']==k]
        for r in (group if dr==100 else group[:1]):
            x,y = pair(r,'neutral')
            i = len(cases)
            for key,frame in [('input',x),('target',y)]:
                frame.transpose(2,0,1).astype('<f4').tofile(DEST/f'fixtures/{i}-{key}.bin')
            cases.append(dict(i=i,width=x.shape[1],height=x.shape[0],dr=dr,kind=k))
    if len(cases)!=15:
        raise ValueError('Unexpected development subset')
    (DEST/'cases.json').write_text(json.dumps(cases))


if __name__ == '__main__':
    prepare()
