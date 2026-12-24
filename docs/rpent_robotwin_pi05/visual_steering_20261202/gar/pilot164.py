"""Two pending recordings double as a bounded same-state camera comparison."""
import os,sys,subprocess,resource,hashlib,time,json,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from switch155 import M,G,B,read,write,sample
from plan158 import D
from native164 import updated
H=G/'handoff164'
SOURCES={'dense158.py':'37485351af986cac3a279907bf63bbebafe42ab590d4b46cac6d00abfea90f9d',
 'capture159.py':'75ed1aa605b32fe3b8a470215a7ba13dbaec3424aa69a76f974a7693a6e2721f'}
def owner():
    q=read(G.parents[1]/'queue.json')
    assert q['stage']=='gar159_capture_resume' and q['pid']==read(G/'handoff163/saved.json')['controller']
    assert q['cards']==[5,6] and not (D/'pause').exists()
    assert shutil.disk_usage(D).free>30*2**30
    a=read(M/'prefix_audit164.json')['stats']
    assert a['checked']>=200 and a['matching_ticks']>=30000 and a['bad']==0
def load(spec):
    path=M/spec
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SOURCES[spec]
    return updated(path.read_text())
def one(pair):
    import capture152 as cap
    key,card=pair
    t=time.time()
    row=next(r for r in read(D/'manifest159.json')if r['key']==key)
    assert not (D/key/'pass.json').exists()
    folder=H/key
    folder.mkdir(exist_ok=True)
    e=cap.environment(card)
    e.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',GAR_TWIN_PROBE164='1')
    e['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    scope=read(Path(e['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert scope['physical_gpu']==card and str(card)==e['CUDA_VISIBLE_DEVICES'] and e['LD_PRELOAD']==scope['marker_path']
    with (H/(key+'.log')).open('ab') as f:
        subprocess.run([cap.AP,'-Bu',M/'pilot_camera164.py','shoot',json.dumps([row])],cwd=B/'rpent',
                        env=e,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=760)
    a=read(folder/'pass.json');r=read(H/(key+'.json'))
    assert a['control']==row['control'] and a['success'] and a['settled'] and a['old_pixels']
    assert len(r['tests'])>=12 and r['breaks']==0 and r['saved']>180
    dest=D/key
    dest.mkdir(exist_ok=True)
    assert not (dest/'pass.json').exists()
    assert not (dest/'rgb.part').exists() or (dest/'rgb.part').stat().st_mtime<t-3600
    for name in ['rgb.npy','execution.npz','q.npy','pass.json']:(folder/name).replace(dest/name)
    print('verified',key,r['saved'],r['real'],round(time.time()-t,2),flush=True)
def main():
    owner()
    H.mkdir(exist_ok=True)
    s=load('dense158.py')
    assert s.count("dest=D/r['key']")==1
    target=M/'pilot_camera164.py'
    write(target,s.replace("dest=D/r['key']","dest=G/'handoff164'/r['key']"))
    if sys.argv[1]=='check':return
    a,b=resource.getrlimit(resource.RLIMIT_NOFILE)
    if a<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(b,8192)if b>0 else 8192,b))
    tests=[('281-place-0',5),('61-place-0',6)]
    print('pilot',tests,sample(),flush=True)
    with ThreadPoolExecutor(2) as ex:
        jobs=[ex.submit(one,r)for r in tests]
        with (H/'pilot.jsonl').open('a')as f:
            while not all(fu.done() for fu in jobs):
                print(json.dumps(sample()),file=f,flush=True)
                time.sleep(3)
        for job in jobs:job.result()
    write(H/'tested.json',dict(tests=tests,time=time.time()))
if __name__=='__main__':main()
