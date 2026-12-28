"""Run the verified frozen geometry teacher, partitioned by source key, within the queue lease."""
from pathlib import Path
import sys,os,time,json,subprocess,shutil

here=Path(__file__).resolve().parent
h=here.parents[1]/'handoff182'
p=h/'pi185'
y=h/'x185'
read=lambda x:json.loads(x.read_bytes())
PY=Path.home()/'venvs/fastwam-7faa-py310-cu128/bin/python'
cold=Path('/data2')/Path.home().name/'gar183'
out=cold/'omni185-fp16'
size=617684

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    owner=read(here.parent/'five182/foreground.json')
    assert owner['name']=='labels185' and int(os.environ['X185_KEEPER'])==owner['pid']
    assert read(h/'joint185/audit185.json')['physical_starts']==size
    assert any(r['method']=='fp16' and r['storage']=='torch.float16' and r['cos']>.998 and r['change']<.05
               for r in read(p/'precision-6.json'))
    assert cold.is_dir() and not out.is_symlink()
    out.mkdir(exist_ok=True)
    used=sum(f.stat().st_size for f in out.glob('keys-*.safetensors'))
    assert shutil.disk_usage(out).free>=max(0,114*2**30-used)+32*2**30
    t=time.monotonic()
    for attempt in range(3):
        jobs=[]
        for card,a,b in ((5,0,308224),(6,308224,size)):
            with (p/f'produce-{card}.log').open('ab') as f:
                jobs.append(subprocess.Popen([PY,'-Bu',here/'encode185.py','--pool','all','--start',str(a),
                    '--stop',str(b),'--batch','20','--shard','1024','--compute','fp16','--out',out],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card)),cwd=here,stdout=f,stderr=f))
        done=set()
        while len(done)<2:
            for j,proc in enumerate(jobs):
                if j in done or proc.poll() is None:continue
                done.add(j)
                if proc.returncode:
                    for other in jobs:
                        if other.poll() is None:other.terminate()
                    done={0,1}
                    break
            if len(done)<2:time.sleep(5)
        status=[proc.wait() for proc in jobs]
        print('attempt',attempt,status,flush=True)
        if status==[0,0]:break
        if not any(rc in (-9,137,-11) for rc in status):raise RuntimeError('label worker failed')
        time.sleep(10)
    if status!=[0,0]:raise RuntimeError(status)
    subprocess.run([PY,'-Bu',here/'physical185.py','--shards',out],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    record=dict(keys=size,seconds=time.monotonic()-t,files=len(list(out.glob('keys-*.safetensors'))),
                dtype='fp16',done=time.time(),bytes=sum(f.stat().st_size for f in out.glob('keys-*.safetensors')))
    tmp=p/'labels.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(p/'labels185.json')
    print(record,flush=True)

if __name__=='__main__':run()
