"""Isolated pi187 data order and 30 cache maps. Keep the four joint-space guide channels."""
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

def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    from schedule import revised
    T.mkdir(exist_ok=True)
    J.mkdir(exist_ok=True)
    for name in ['dense158','catalog.npy','lengths.npy','population.json','bank148','bank148.json','speed152.json']:
        dst=J/name
        src=(W if name in ('dense158','catalog.npy','lengths.npy','population.json') else H)/'joint185'/name
        if not dst.is_symlink():dst.symlink_to(src.resolve(strict=True))
        assert dst.resolve(strict=True)==src.resolve()
    pop=read(J/'population.json')
    data=read(J/'dense158/manifest159.json')
    assert len(data)+108==pop['episodes']==2981 and pop['starts']-12==651034
    if not (J/'draws64.json').exists():revised()(J,data,64,'joint')
    a=read(J/'draws64.json')
    seq=np.load(J/'draws64.npy',mmap_mode='r')
    assert len(seq)==8000000 and not ((seq>=20068)&(seq<20080)).any()
    lookup=np.load(W/'x186/lookup.npy',mmap_mode='r')
    assert (lookup[seq,3]>=0).all()
    ids=lookup[seq,0]
    freq=np.bincount(ids,minlength=2981)
    seen=freq[2713:]>0
    targets=[sum(r['by_role'].values()) for r in a['tasks']]
    assert targets==[1600000]*5 and len(a['edges'])==31
    for i,(lo,hi) in enumerate(zip(a['edges'],a['edges'][1:])):
        j=J/f'active/64-{i}'
        slots=np.load(j/'slots.npy',mmap_mode='r')
        assert slots[seq[lo*64:hi*64]].min()>=0 and hi%500==0
    report=dict(episodes=2981,physical=651034,per_task=targets,parts=len(a['edges'])-1,slots=a['cache_slots'],
                max_gib=a['max_gib'],follow=sum(r['by_role']['follow'] for r in a['tasks']),
                draw_sha=a['draw_sha256'],manifest=sha(J/'dense158/manifest159.json'),
                added=[int(freq[i:j].sum()) for i,j in [(2713,2799),(2799,2923),(2923,2981)]],
                distinct_new=[int((freq[i:j]>0).sum()) for i,j in [(2713,2799),(2799,2923),(2923,2981)]],
                first_new=int(np.flatnonzero(ids>=2923)[0]//64),seen=int(seen.sum()))
    write(T/'draw-check.json',report)
    print(report)
if __name__=='__main__':run()
