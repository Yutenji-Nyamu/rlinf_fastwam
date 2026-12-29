"""Take the low-load tail of the active 24-client capture. Run an
unmodified and a candidate simulation, serially on a single allocated GPU.
Never launch during training. The foreground handoff waits for idle cards.
"""
import json,time,os,sys,subprocess,fcntl
from pathlib import Path
X=Path(__file__).resolve().parent
G=X.parents[1]
H=G/'handoff182'
Z=H/'x186'
A=X.parent/'five182'
U=H/'recoverwide'
B=G.parents[2]
sys.path[:0]=[str(X),str(A),str(B/'ops')]
from size_runtime import environment,AP,B as project
def load(p):return json.loads(p.read_bytes())
def main():
    start=time.monotonic()
    dest=Z/'testconst/serial'
    dest.mkdir(exist_ok=True)
    assert not any(dest.iterdir())
    lease=load(Z/'current.json')
    def idle_stage():
        return (time.monotonic()-start<7200 and
            lease['phase']=='poolplus-await-deck' and lease==load(Z/'current.json') and
            not (H/'poolplus186/full/x186/check_poolplus.json').exists() and
            not (Z/'returned.json').exists() and (Path('/proc')/str(lease['worker'])).exists())
    def used():
        s=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        return {int(i):int(m) for i,m in (v.split(',') for v in s.splitlines())}
    while idle_stage():
        r=load(U/'current.json')
        if r['episodes']>=111:
            mem=used()
            if min(mem.values()) < 12100:
                card=min(mem,key=mem.get)
                break
        time.sleep(5)
    else:return
    print('starting',time.time(),card,mem,r,flush=True)
    cfg=environment(card)
    cfg['PYTHONPATH']+=os.pathsep+str(X.parent/'multi181')
    assert cfg['CUDA_VISIBLE_DEVICES']==str(card) and load(Path(cfg['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    (dest/'go').touch()
    for label in ['original','active']:
        if not idle_stage():break
        with (dest/(label+'.log')).open('xb')as f:
            subprocess.run([AP,'-Bu',str(X/'eeonlycheck186.py'),'0','816','229',str(card),str(dest),label],
                cwd=project/'rpent',env=cfg,stdout=f,stderr=f,stdin=subprocess.DEVNULL,check=True)
        print(label,time.time(),load(dest/(label+'.json')),flush=True)
if __name__=='__main__':main()
