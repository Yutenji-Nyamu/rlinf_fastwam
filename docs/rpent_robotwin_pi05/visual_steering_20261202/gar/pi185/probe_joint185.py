"""Single bounded GPU pilot after production labels, under the queue lock and X checkpoint handoff."""
from pathlib import Path
import time,math,os,sys,subprocess,json,statistics
from joint_deck185 import D,W,J,M,B,PY,read,write,environment
from pilot import maps174

def run():
    fg=read(M/'five182/foreground.json')
    assert fg['name']=='joint185_probe' and fg['pid']==int(os.environ['X185_KEEPER'])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    assert read(W/'pi185/labels185.json')['keys']==617684
    assert read(D/'active159.json')==dict(part=0,map=str(J/'active/64-0/slots.npy'))
    assert read(W/'joint185/audit185.json')['episodes']==2799
    assert not (D/'passed143.json').exists()
    # Only the first 768 windows are touched in probe mode.
    with maps174.lease(J/'active/64-0',True):
        subprocess.run([PY,'-Bu',D/'train142.py','probe'],cwd=B,check=True,
          env=dict(environment(),CUDA_VISIBLE_DEVICES='5,6',GAR185_LABELS_WARM='0',GAR185_LABELS_PARTIAL='0'))
    a,b=read(D/'passed143.json')['rows']
    sec=statistics.median(max(x,y)for x,y in zip(a['step_seconds'][5:11],b['step_seconds'][5:11]))
    assert all(row['step']==12 and row['cache']['batches']==24 and sum(row['hist'])==384 for row in (a,b))
    assert all(row['trainable']>693436448 and row['aux185']['step']==12 and
               all(math.isfinite(n) for n in row['aux185'].values()) for row in (a,b))
    result=dict(step=12,global_batch=64,seconds=sec,windows_sec=64/sec,peak=[row['allocated']for row in (a,b)],
                aux=[row['aux185']for row in (a,b)],trainable=a['trainable'])
    write(W/'pi185/joint-probe.json',result)
    print(result,flush=True)

if __name__=='__main__':run()
