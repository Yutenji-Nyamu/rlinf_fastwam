"""Rebuild the source overlay from a Git checkout. Does not run jobs or install packages."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

G=Path(__file__).resolve().parent
R=G/'runtime146'
E=G.parents[3]/'exports/visual-steering-1202'
GAR=Path('size-ranking-1207/cabinet-priority/gar117')
DOC=Path('rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar')

def read(f):
    return json.loads(f.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(data):
    return b'\n'.join(line.rstrip() for line in data.splitlines()).strip()+b'\n'

def materialize(dst: Path, data: Path|None=None):
    idx=read(R/'sources.json')
    sources={'r':R,'g':G,'e':E}
    prepared={}
    for name,(source,format_id,expected) in idx.items():
        kind,rel=source.split('/',1)
        part,path=name.split('/',1)
        file=sources[kind]/rel
        if not file.resolve().is_relative_to(sources[kind].resolve()):
            raise ValueError(source)
        c=canonical(file.read_bytes())
        raw=(c,c[:-1],c+b'\n',c.replace(b'\n',b'\r\n'))[format_id]
        if digest(raw)!=expected:
            raise ValueError('Wrong Git revision or modified file: '+source)
        if name.endswith('.py'):
            compile(raw,name,'exec')
        else:
            json.loads(raw)
        target={'functions':DOC,'driver':GAR/'driver'}.get(part)
        if target is None:
            target=GAR/part if part.endswith(('141','143')) else Path(part)
        prepared[target/path]=raw
    assert len(prepared)==len(idx)
    for k,v in read(R/'accepted.json')['files'].items():
        if digest(prepared[GAR/'native141'/k])!=v:
            raise ValueError(k)
    for role,ref in read(R/'environment.json')['packages'].items():
        f=G.parent/'drawer192'/('env-'+role+'.txt')
        pkgs=sorted(x for x in f.read_text(encoding='utf-8-sig').splitlines() if not x.startswith('#'))
        assert len(pkgs)==ref['count'] and digest(('\n'.join(pkgs)+'\n').encode())==ref['sorted_lf_sha256']
    prepared[GAR/'native141/accepted.json']=(R/'accepted.json').read_bytes()
    for name in ['solver-cache-verified.json','cabinet-screened-reset-verified.json']:
        assert read(R/name)['equivalent']
        prepared[Path('size-ranking-1207')/name]=(R/name).read_bytes()
    for name in ['training146.yaml','sidney_sft_base.yaml','recipe146.json']:
        prepared[GAR/'templates'/name]=(R/name).read_bytes()
    if data:
        targets={'eval142clock.npz':GAR/'eval143/eval142clock.npz',
                 'cabinet-train-origin192-v1.json':Path('public/cabinet-train-origin192-v1.json'),
                 'windows.json':GAR/'templates/windows.json'}
        for name,sha in read(R/'files.json')['processed']['hashes'].items():
            raw=(data/name).read_bytes()
            if digest(raw)!=sha:
                raise ValueError(name)
            prepared[targets[Path(name).name]]=raw
    dst=dst.resolve()
    dst.mkdir(exist_ok=False,parents=True)
    for name,body in prepared.items():
        f=dst/name
        if not f.resolve().is_relative_to(dst):
            raise ValueError(name)
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(body)
        if f.read_bytes()!=body:
            raise IOError(name)
    print('Source files',len(idx),'total with support files',len(prepared))
    print('Set local model, interpreter and runtime paths before execution. See 95_runtime146.md.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('new_directory',type=Path)
    p.add_argument('--data',type=Path,help='Root of GAR108 including reproduction/')
    args=p.parse_args()
    materialize(args.new_directory,args.data)
