"""Supplemental CPU follow runs. The 50k run remains in the main terminal job."""
from pathlib import Path
import hashlib,json,os,sys,time
from evalfollow import BASE,run
def launch(step):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    d=BASE/('extension-base' if step==10500 else 'run')
    assert step in (10500,30000)
    while json.loads((d/'latest.json').read_bytes())['step']<step:time.sleep(20)
    ckpt=d/f'step-{step:06d}.pt'
    out=BASE/'follow-progress'/str(step)
    h=hashlib.sha256()
    with ckpt.open('rb') as f:
        for buf in iter(lambda:f.read(1<<24),b''):h.update(buf)
    if not (out/'done.json').is_file():run(ckpt,out,h.hexdigest())
    data=json.loads((out/'done.json').read_bytes())
    assert data['revision']==h.hexdigest() and data['groups']==778 and data['outputs']==3215
    print('verified',step,data,flush=True)
if __name__=='__main__':launch(int(sys.argv[1]))
