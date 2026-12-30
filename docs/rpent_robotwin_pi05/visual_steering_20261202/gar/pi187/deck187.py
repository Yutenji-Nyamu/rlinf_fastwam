"""Stage a separate pi187 deck from the actual pi185 production implementation."""
from pathlib import Path
import sys,os,hashlib,json,time,shutil,subprocess
import numpy as np
R=Path(__file__).resolve().parent
M=R.parent
G=M.parent
A=M/'five182'
H=G/'handoff182'
T=H/'pi187'
I=M/'pi185'
W=H/'pool187/full'
L=Path.home()/'gar183/pool187/full'
J=T/'joint185'
D=G/'main187-joint-64-12'
X=M/'xlong186'
def read(p):return json.loads(p.read_bytes())
def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False))
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sys.path[:0]=[str(I),str(A),str(M)]
sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))

def setup():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    from production185 import D as old, B, PY, job
    assert not (job.parent/'gar187-five').exists()
    assert not (T/'entered.json').exists()
    D.mkdir(exist_ok=True)
    from types import SimpleNamespace
    from unittest.mock import patch
    # Re-use X's verified time selection; the arm bits here only select a timestamp.
    import inspect,ast
    src=(X/'semguide186.py').read_text()
    table=ast.get_source_segment(src,next(n for n in ast.parse(src).body if getattr(n,'name','')=='table'))
    ns=dict(D=W/'x186',POOL=J,read=read,np=np)
    exec(compile(table,'semguide186.py','exec'),ns)
    def load(key):return np.load(W/'x186'/(key+'.npy'),mmap_mode='r')
    starts=load('lookup')[:,3]
    flags=ns['table'](SimpleNamespace(starts=starts,action=load('actions'),state=load('proprio')))
    assert flags.shape==(651034,4) and len(starts)==857843
    np.save(D/'events187.npy',flags);np.save(D/'frames187.npy',starts)
    for f in old.glob('*.py'):
        src=f.read_text()
        if f.name=='train142.py':
            src=src.split("if __name__=='__main__':")[0]+"if __name__=='__main__':main(sys.argv[1])\n"
            src=src.replace('Sft185_joint','Sft187_joint').replace("policy='h160_k20_d74_cos2_v1'","policy='pi187_sem50_h160_k20_d74_cos2'")
        if f.name=='guide182.py':
            src+='\nfrom masks187 import targets\n'
        if f.name=='train142_worker.py':
            src=src.replace("labels185:open_reader","pi_labels187:open_reader")
        if f.name=='style_data152.py':
            # Preserve historic 182 + 185 targets. For the new recovery sets,
            # use issued suffix commands, not EE prefix placeholders or q[t+1].
            src=src.replace('return rgb,q','''act=None
        if j>=2799-108:
            with np.load(p/'execution.npz') as f:act=f['act']
            assert r['style']=='recovery' and r['starts'][0]==r['cut'] and act.shape==(r['stop'],14)
        return rgb,q,act''').replace('rgb,q=self.episode(j)','rgb,q,issued=self.episode(j)')
            src=src.replace("a=q[np.minimum(np.arange(1,H+1)+t,r['stop'])]","a=q[np.minimum(np.arange(1,H+1)+t,r['stop'])] if issued is None else issued[np.minimum(np.arange(H)+t,r['stop']-1)]")
            assert 'issued[np.minimum' in src
        src=src.replace('gar185-five','gar187-five')
        compile(src,f.name,'exec')
        (D/f.name).write_text(src)
    for key in ('label114.json','mix143.json','pool140d_labels.json'):
        shutil.copyfile(old/key,D/key)
    shutil.copyfile(R/'masks187.py',D/'masks187.py')
    labels=(X/'poolplus_reader.py').read_text().replace('from pi185.physical185','from physical185').replace('from pi185.fk185','from fk185')
    labels+='\ndef open_reader(cfg,rank):\n    return Reader(Path('+repr(str(W))+'),Path('+repr(str(L))+'))\n'
    (D/'pi_labels187.py').write_text(labels)
    write(D/'active159.json',dict(part=0,map=str(J/'active/64-0/slots.npy')))
    receipts={f.name:sha(f) for f in D.iterdir() if f.suffix in ('.py','.npy','.json') and f.name not in ('active159.json','production.json')}
    write(D/'production.json',dict(code=receipts,data=read(T/'draw-check.json'),base='original pi05 RT2',batch=64,
          micro=16,updates=125000,save=500,anchors=[112500,125000],labels='pool187/full',follow=.25,focus=.60,semantic=.50))
    print('ready',len(receipts),flags.shape,flush=True)
def env(cuda=''):
    from production185 import env as inherited
    return dict(inherited(D),CUDA_VISIBLE_DEVICES=cuda,GAR185_LABELS=str(L),GAR185_HOME=str(W),
                GAR185_LABELS_WARM='0',GAR185_LABELS_PARTIAL='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
if __name__=='__main__':
    setup()
    from production185 import PY,B
    for cmd in [[D/'train142.py','check'],[R/'verify187.py']]:
        subprocess.run([PY,'-Bu',*cmd],cwd=B,check=True,env=env())
