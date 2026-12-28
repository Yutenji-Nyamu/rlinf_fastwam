"""Second review recheck, CPU only. Never overwrite the strict geometry responses."""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


M = Path(__file__).resolve().parent
sys.path.insert(0, str(M/'baseline183'))
import blindrun185 as strict
from arm183 import load
from agent_replay185 import convert

C = strict.BASE
SOURCE = C/'blind185-geometry'
OUTPUT = C/'blind185-compatible'
SRC = C/'blind185a/inputs'


def split(model, points):
    """Only separate an explicit opening from an explicit pose at exactly the same hand and slot."""
    result = []
    for d in points:
        if not isinstance(d, dict):
            raise ValueError('malformed point')
        fields = set(d)-{'arm','slot','opening'}
        if 'opening' not in d or not fields:
            result.append(d)
            continue
        if model=='fast':
            if 'xyz' not in fields or fields-{'xyz','pitch','yaw','roll'}:
                raise ValueError('unsupported pose fields')
        elif fields not in ({'delta_cm'}, {'delta_rpy_rad'}):
            raise ValueError('unsupported delta fields')
        pose = dict(d)
        opening = dict(slot=d['slot'], arm=d['arm'], opening=pose.pop('opening'))
        assert dict(pose, **opening) == d
        result.extend([pose, opening])
    if len(result)==len(points):
        raise ValueError('no combined fields')
    if len(result)>4:
        raise ValueError('over budget: '+str(len(result)))
    return result


def decode(folder, model, raw, arms):
    row = json.loads(raw)
    verdict = row['verdict']
    assert verdict in ('accept','edit','invalid')
    out = dict(source_sha256=hashlib.sha256(raw).hexdigest(), original=verdict,
               verdict=verdict, rule='unchanged', sec=row['sec'], tokens=row['n_out'])
    if verdict=='edit':
        convert(model, row['guides'])
        out['guides']=row['guides']
    elif verdict=='accept':
        assert not row['guides']
        out['guides']=[]
    else:
        out['strict_error']=row['error']
        if row['error']==model+' fields':
            try:
                points=strict.parse(row['answer'], model)
                expanded=split(model, points)
                guides=strict.guides(folder, model, expanded, arms)
                convert(model, guides, compatible=True)
                out.update(rule='split_opening', verdict='edit', guides=guides, points=points)
            except (ValueError,TypeError,KeyError,AttributeError,SyntaxError,OverflowError,IndexError) as exc:
                out['error']=str(exc)[:90]
    return out


def write(path, row):
    tmp = path.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False))
    tmp.replace(path)


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert C==Path('/data2')/Path.home().name/'gar183'
    assert SOURCE.resolve()!=OUTPUT.resolve() and not OUTPUT.is_symlink()
    keys=json.loads((SRC/'index.json').read_bytes())
    assert len(set(keys))==len(keys)==28 and all(re.fullmatch('[0-9a-f]{12}', k) for k in keys)
    arms=load(C/'caseP1/card5/example-0/kinematics.npz')
    report={}
    for model in ('fast','pear'):
        d=OUTPUT/model
        assert not d.is_symlink()
        d.mkdir(exist_ok=True,parents=True)
        rows=[]
        for key in keys:
            src=SOURCE/model/(key+'.json')
            if not src.is_file():
                continue
            raw=src.read_bytes()
            path=d/src.name
            if path.exists():
                row=json.loads(path.read_bytes())
                assert row['source_sha256']==hashlib.sha256(raw).hexdigest(), path
            else:
                row=decode(SRC/key, model, raw, arms)
                write(path, row)
            rows.append(row)
        report[model]=dict(scored=len(rows), pending=len(keys)-len(rows),
                           strict=Counter(r['original'] for r in rows),
                           compatible=Counter(r['verdict'] for r in rows),
                           split=sum(r['rule']=='split_opening' for r in rows),
                           invalid=Counter(r.get('error', r.get('strict_error')) for r in rows if r['verdict']=='invalid'),
                           invalid_at_limit=sum(r['verdict']=='invalid' and r['tokens']==420 for r in rows))
    complete=all(not r['pending'] for r in report.values()) and (SOURCE/'summary.json').is_file()
    write(OUTPUT/('summary.json' if complete else 'progress.json'), report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
