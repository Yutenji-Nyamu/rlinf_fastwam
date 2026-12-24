"""Separate GAR run from the original 50k expert. Align decay length and expose focus starts throughout."""
from pathlib import Path
import sys,os,hashlib,subprocess,shutil,time,ast,json
from switch155 import M,G,B,read,write,OPS
from run152 import PY,env,ENV,JOBS
import maps159
H=G/'handoff170'
T=G/'train170-32-12'
J=JOBS/'gar170-one'
P=G/'candidate169'
A=G/'train159-32-12'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def put(path,s):
    if path.suffix=='.py':compile(s,path.name,'exec')
    if not path.exists() or path.read_text()!=s:write(path,s)
def generate():
    assert not J.exists() and not (H/'saved.json').exists()
    H.mkdir(mode=0o700,exist_ok=True)
    T.mkdir(mode=0o700,exist_ok=True)
    assert H.resolve()==H and T.resolve()==T
    for f in A.iterdir():
        if f.suffix=='.py' or f.name in ('mix143.json','label114.json','pool140d_labels.json'):
            shutil.copy2(f,T/f.name)
    expected=read(M/'mapcheck169.json')
    for i,r in enumerate(expected['parts']):
        v=P/'active'/f'32-{i}';d=H/'active'/v.name
        d.mkdir(parents=True,exist_ok=True)
        assert digest(v/'slots.npy')==r['sha256']==read(v/'map.json')['sha'] and r['seen']==6503
        for name in ('order.npy','slots.npy','map.json'):shutil.copy2(v/name,d/name)
    modified=(A/'style_data152.py').read_text().replace('start+edge+pick(size,self.phase[start]+edge)','start+edge+int(rng.integers(size))')
    assert modified==(P/'style_data152.py').read_text()
    put(T/'style_data152.py',modified)
    entry=next(q.value for q in ast.walk(ast.parse((M/'candidate169.py').read_text()))if isinstance(q,ast.Constant) and isinstance(q.value,str) and 'schedule=edges('in q.value and 'recipe_file='in q.value)
    sched=entry[entry.index('    recipe_file='):entry.index('    loc=')]
    for key in ('train142.py','train142_worker.py'):
        original=(A/key).read_text()
        code=original.replace('gar159-one','gar170-one').replace('VisualSteeringSft159_','VisualSteeringSft170_')
        if key=='train142.py':
            assert code.count("    loc=HERE.parent/'handoff159'")==1
            code=code.replace("    loc=HERE.parent/'handoff159'",sched+"    loc=HERE.parent/'handoff170'")
        put(T/key,code)
    write(T/'active159.json',dict(part=0,map=str(H/'active/32-0/slots.npy')))
    test=(M/'test159.py').read_text().replace('from build159 import directory,W','from prepare170 import H as W, T\ndef directory(w,l):return T').replace('gar159-one','gar170-one')
    test=test.replace("    data=ds.metadata(c)","    assert c.actor.optim.total_training_steps==100000 and c.actor.optim.lr_warmup_steps==1000\n    data=ds.metadata(c)")
    put(M/'test170.py',test)
    evaluation=(M/'eval159.py').read_text().replace('gar159-one','gar170-one').replace('train159_eval','train170_eval').replace('handoff159','handoff170').replace("G/'style-selection159'","G/'handoff170/style-selection159'").replace("M/'eval159.json'","H170/'eval170.json'").replace("H170/'eval170.json'","G/'handoff170/eval170.json'")
    put(M/'eval170.py',evaluation)
    put(M/'reply170.py',(M/'reply159.py').read_text().replace("W=G/'handoff159'","W=G/'handoff170'"))
def test(kind):
    subprocess.run([PY,'-Bu',M/'test170.py',kind,'32','12'],cwd=B,env=dict(env(T),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True,timeout=385)
def main():
    generate()
    with maps159.lease(H/'active/32-0',True):
        test('check')
        test('images')
    for file,mode in [('eval170.py','plan'),('reply170.py','check'),('reB163.py','test')]:
        subprocess.run([PY,'-Bu',M/file,mode],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(OPS),OMP_NUM_THREADS='1'),check=True,timeout=260)
    check=read(T/'tested159.json');plan=read(H/'eval170.json')
    assert check['optim_steps']==100000 and check['cache'] and plan['groups']==19 and plan['follow']==93
    proof=dict(time=time.time(),test=check,evaluation=plan,images=read(T/'read159.json'),
               sources={str(x.relative_to(G)):digest(x)for x in [*T.glob('*.py'),M/'eval170.py',M/'reply170.py',M/'test170.py']})
    write(H/'preflight.json',proof)
    print('preflight passed',check,proof['images'],flush=True)
if __name__=='__main__':
    if not os.path.samefile(PY,sys.executable):os.execve(PY,[str(PY),'-Bu',__file__,'check'],dict(ENV,PYTHONPATH=str(OPS),CUDA_VISIBLE_DEVICES=''))
    main()
