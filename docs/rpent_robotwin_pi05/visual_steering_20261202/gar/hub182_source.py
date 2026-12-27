"""Freeze the experiment sources and the two evaluation revisions, excluding logs and host settings."""
from pathlib import Path
import zipfile,re,os,hashlib,json,sys,ast,importlib.metadata
U=Path(__file__).resolve().parent
M=U.parent;A=M/'five182';G=M.parent;B=G.parents[2]
H=G/'handoff182';J=B.parents[1]/'models/cabinet-clean-192/gar182-five'
P=J.parents[1]/'protected-eval/gar182-five-mid-20261227'
T=G/'train182-joint-32-12'
L=sorted((J/'launches').iterdir())[14]
OLD=H/'compare182/original'
src={}
def collect(d,tag,files):
    for q in files:
        if isinstance(q,str):q=d/q
        assert q.resolve()==q and q.is_file()
        k=tag+'/'+q.name
        if k in src:assert src[k]==q
        src[k]=q
def pys(d,tag):collect(d,tag,sorted(d.glob('*.py')))
pys(T,'train182-joint-32-12')
pys(G/'eval182ext','eval182ext')
pys(G/'native141','native141')
pys(M/'multi181','review146/multi181')
pys(OLD,'midpoint-overrides')
collect(A,'review146/five182',[x for x in sorted(A.glob('*.py'))if not any(s in x.name for s in ('guard','clear','publish','ship','prune','clean','house','delete'))])
collect(A,'review146/five182',['halfseeds182.json','branch-pass.json','banks182.json','study.json','sealed.json'])
collect(H,'handoff182',['eval-profile.json','cache-choice.json'])
collect(H/'joint','handoff182/joint',['population.json','draws32.json']+[f'completed{i}.json' for i in range(15)])
collect(J,'training',['recipe.json','trainable-scope.json','activation-policy-rank-0.json'])
collect(P,'training',['checkpoint-loss-history.json','retention118.json'])
collect(L,'training',['acceptance_driver.py','size_entry.py','resolved.yaml','size_ranking.yaml'])
collect(H/'mid182','midpoint',['pinned.json','result.json','returned.json'])
collect(H/'compare182','performance',['verdict.json','paired-check.json'])
collect(H/'compare182/separate','performance',['proof.json'])
collect(B/'ops','ops',['cabinet_policy73.py','cabinet_preview75.py','cabinet_route112.py','gar_ae124.py','gar_policy119.py'])
for f in ('run152.py','switch155.py','screen181.py','record182.py','follow154.py','select159.py','screen154.py'):
    if (M/f).is_file():collect(M,'review146',[f])
mods={f.stem:(path,tag,f) for path,tag in [(B/'training','training-lib'),(B/'inference','inference'),(B/'ops','ops'),(M,'review146'),(M/'multi181','review146/multi181'),(A,'review146/five182')]for f in path.glob('*.py')}
seen=set()
while True:
    todo=set(src.values())-seen
    if not todo:break
    for q in todo:
        seen.add(q)
        if q.suffix!='.py':continue
        for node in ast.walk(ast.parse(q.read_bytes())):
            names=[node.module]if isinstance(node,ast.ImportFrom)else [a.name for a in node.names]if isinstance(node,ast.Import)else []
            for nm in names:
                if nm in mods and not re.search('publish|ship|cleanup|prune|archive|delete|^scp|^upload',nm):
                    d,tag,f=mods[nm]
                    collect(d,tag,[f])
out={};checks={}
for k,q in sorted(src.items()):
    b=q.read_bytes()
    for path,name in [(str(Path('/data2')/Path.home().name),'<COLD>'),(str(Path('/data')/Path.home().name),'<FAST>'),(str(Path.home()),'<HOME>'),('127.0.0.1','localhost')]:
        b=b.replace(path.encode(),name.encode())
    if b'172.17.0.1:6389' in b:b=b.replace(b'172.17.0.1:6389',b'localhost:6389')
    if q.suffix=='.py':compile(b,k,'exec')
    if q.suffix=='.json':json.loads(b)
    inspect=b.replace(b"b'/home/'in z.read(k) or b'/data/'in z.read(k)",b'').replace(b'teachers/data/',b'teachers/').replace(rb"(?i)/home/|/data2?/|://|password|secret|token",b'').replace(rb"(?i)(/(?:home|data2?|root)/|password|bearer |access_token|://)",b'')
    bad=re.search(rb'(?i)/(?:home|data2?)/|bearer |password|private.key|api_key|access_token|github_pat_|ssh-rsa|ghp_[A-Za-z0-9]{15,}|-----BEGIN |(?:^|[\s=])(?:https?://)?(?:10|172|192)\.\d+\.\d+\.\d+',inspect)
    if os.fsencode(Path.home().name) in b or bad:
        print('needs review',k,bad.start() if bad else -1)
        continue
    out[k]=b
    checks[k]=hashlib.sha256(q.read_bytes()).hexdigest()
assert len(src)==len(out),(len(src),len(out))
out['original-digests.json']=json.dumps(checks,indent=1).encode()
import subprocess
py=Path.home()/'venvs/rlinf-7d07-openpi-robotwin/bin/python'
out['environment.json']=subprocess.check_output([py,'-B','-c',"import json, importlib.metadata as md,sys;print(json.dumps(dict(python=sys.version,modules={nm:md.version(nm) for nm in ('numpy','torch','scipy','transformers','safetensors','tensorboard')})))"])
with zipfile.ZipFile(U/'runtime182.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
    for k,v in out.items():z.writestr(k,v)
print('complete',len(out),hashlib.sha256((U/'runtime182.zip').read_bytes()).hexdigest())
