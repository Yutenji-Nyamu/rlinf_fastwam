"""Run inside the existing owner lease. A resumes from its last complete two-rank save."""
from pathlib import Path
import sys,time,subprocess,os,json,traceback
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
sys.path[:0]=[str(B/'ops'),str(G/'apply141'),str(G/'queue142')]
from gar_priority117 import PY,ENV,read,save,status,OPS
from run149 import JOBS,candidates,matrix,train
from timing137_gate import free_mib
W=G/'handoff152'
A=JOBS/'gar149a-one'
def env(path):
    return dict(ENV,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        PYTHONPATH=os.pathsep.join(map(str,[path,B/'training',B/'rlinf',OPS])))
def stage(name,**kw):
    status('gar152_'+name,cards=[5,6],task='put_object_cabinet',**kw)
    print(time.ctime(),name,kw,flush=True)
def resume(dry=False):
    subprocess.run([PY,'-Bu',M/'resume152.py','test'if dry else 'run'],cwd=B,check=True,
        env=dict(env(G/'train149a'),CUDA_VISIBLE_DEVICES=''if dry else '5,6'))
def finish():
    stage('resume_a',target=50000,at=read(A/'retention118.json')['latest'])
    if read(A/'retention118.json')['latest']<50000:resume()
    for arm in 'ab':
        if arm=='b':
            stage('probe_b',target=12)
            train(arm,'probe')
            assert len(read(G/'train149b/passed143.json')['rows'])==2
            stage('train_b',target=50000,starts=20080)
            train(arm,'run')
        paths=candidates(JOBS/f'gar149{arm}-one')
        stage('eval_'+arm,groups=19,candidates=[int(p.name[12:])for p in paths],episodes=3648)
        matrix(arm,paths,'select')
        report=read(G/f'one-selection149{arm}/overall.json')
        assert (report['groups'],report['episodes'])==(19,3648)
        save(G/'handoff149'/f'{arm}.json',dict(time=time.time(),report=report))
def main():
    ticket=read(W/'saved.json')
    launch=Path(ticket['launch'])
    assert read(launch/'outcome.json')['cleanup_completed'] and read(A/'retention118.json')['latest']==ticket['step']
    stage('acquire',step=ticket['step'])
    while min(free_mib(12))<62000:time.sleep(3)
    try:
        stage('capture',styles=102,recovery=8)
        subprocess.run([PY,'-Bu',M/'capture152.py','full'],env=ENV,cwd=B,check=True)
        if len(list((M/'frames152').glob('*.npz')))!=110:
            subprocess.run([PY,'-Bu',M/'capture152.py','full'],env=ENV,cwd=B,check=True)
        stage('pack',captured=len(list((M/'frames152').glob('*.npz'))))
        # While the data are collected, the isolated recipe and evaluation are staged on CPU.
        for _ in range(120):
            if (W/'go.json').exists():break
            time.sleep(5)
        assert read(W/'go.json')['a']==ticket['step']
        import style_job152
        style_job152.start()
        save(W/'finished.json',dict(time=time.time()))
    except BaseException:
        save(W/'failed.json',dict(time=time.time(),reason=traceback.format_exc()[-1200:]))
        traceback.print_exc()
    finish()
if __name__=='__main__':
    if sys.argv[1]=='test':resume(True)
    else:main()
