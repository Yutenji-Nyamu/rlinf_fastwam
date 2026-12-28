"""Score only the handoff's own regenerated proposals on CPU after both GAR servers exit."""
from pathlib import Path
import json,os,sys,time,subprocess
HERE=Path(__file__).resolve().parent
H=HERE.parents[1]/'handoff182'
X=H/'x185';P=H/'pi185'
def read(f):return json.loads(f.read_bytes())
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    warm=read(P/'review-physics-smoke/summary.json')
    assert warm['baselines']==2 and warm['errors']==0
    deadline=time.monotonic()+3*3600
    end=X/'review-done.json'
    while not end.is_file():
        if time.monotonic()>deadline:raise TimeoutError('review pending')
        time.sleep(12)
    final=read(end)
    assert final['step']==500 and final['rc']==0
    start=final['stamp']
    assert (X/f'review-{start}.started').is_file()
    paths=[p for p in P.glob('review-replay-*/results.json') if int(p.parent.name.rsplit('-',1)[1])>=start and p.stat().st_mtime_ns<=end.stat().st_mtime_ns]
    assert len(paths)==1, paths
    src=paths[0]
    r=read(src)
    assert 0<len(r['rows'])==r['paired']<=r['expected']
    assert not (src.parent/'physics/summary.json').is_file()
    subprocess.run([sys.executable,'-Bu',HERE/'agent_physics.py','--jobs','4','--results',src],cwd=HERE,check=True)
