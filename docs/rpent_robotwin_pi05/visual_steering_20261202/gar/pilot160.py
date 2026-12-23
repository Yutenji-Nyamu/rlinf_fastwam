"""Real two-GPU throughput pilot using just the full episodes touched by the same 128 inputs."""
from pathlib import Path
import os,sys,time,hashlib,subprocess,json,threading,traceback,shutil
from switch155 import M,G,B,read,write
from handoff158 import D,idle,watch
from run152 import PY,env,ENV,JOBS
H=G/'handoff160'
def select():
    p=G/'probe158-32-12'
    sys.path.insert(0,str(p))
    import train142 as tr,style_data152 as ds, numpy as np
    _,c=tr.prepare('probe')
    bank=ds.metadata(c)
    ix=np.array([bank.index(i)for i in range(128)],dtype='<i8')
    assert hashlib.sha256(ix.tobytes()).hexdigest()==read(M/'probe158.json')[0]['inputs']
    keys=set()
    for i in ix:
        if i<ds.NEW:continue
        r=bank.info[bank.pairs[i-ds.NEW][0]]
        if r['style']!='recovery':keys.add(r['key'])
    rows=[r for r in read(D/'plan.json') if r['key']in keys]
    assert len(rows)==len(keys)and len(keys)>0
    write(H/'inputs.json',rows)
def main():
    from concurrent.futures import ThreadPoolExecutor
    from dense158 import launch
    assert read(G.parents[1]/'queue.json')['stage']=='gar152_trial160'
    assert read(JOBS/'gar154-one/retention118.json')['latest']==read(H/'saved.json')['step']
    idle()
    threading.Thread(target=watch,daemon=True).start()
    subprocess.run([PY,'-Bu',__file__,'inputs'],cwd=B,env=dict(env(G/'probe158-32-12'),CUDA_VISIBLE_DEVICES=''),check=True)
    rows=read(H/'inputs.json')
    print('required episodes',len(rows),flush=True)
    assert shutil.disk_usage(D).free>sum(x['n']*691200 for x in rows)+28*2**30
    def lane(i):
        for r in rows[i::24]:
            if not (D/r['key']/'pass.json').exists():launch(5+i%2,[r])
    with ThreadPoolExecutor(24)as pool:list(pool.map(lane,range(24)))
    for r in rows:
        ok=read(D/r['key']/'pass.json')
        assert ok['control']==r['control']and ok['success']and ok['settled']
    write(H/'ready.json',dict(n=len(rows),ticks=sum(r['n']for r in rows)))
    idle()
    for _ in range(60):
        if (M/'compare160.py').is_file():break
        time.sleep(1)
    subprocess.run([PY,'-Bu',M/'compare160.py','test'],cwd=B,env=ENV,check=True)
if __name__=='__main__':
    if sys.argv[1]=='inputs':select()
    if sys.argv[1]=='run':main()
