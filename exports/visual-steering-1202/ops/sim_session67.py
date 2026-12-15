"""A shared timed window for four replay workloads and two camera experiments."""
import concurrent.futures as cf
import sys,os,time,shutil,traceback,threading,subprocess
from pathlib import Path
from sim_width65 import wave,s,HERE
from sim_measure67 import control,twpatch

def job(name,f,*args):
    print(time.ctime(),'start',name,flush=True)
    try:
        f(*args)
        print(time.ctime(),'finished',name,flush=True)
    except Exception:
        print(time.ctime(),'error',name,flush=True)
        traceback.print_exc()
        if name in ('TG','actor'): (root/'TG128'/'abort').touch()

def actor(root):
    env=s.environment(6);env['SIM_TWIN_TASK']='put_object_cabinet'
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_actor67.py',root,'TG128'],env,s.B/'rpent',root/'actor.log',1550,6)

def te(root):
    def one(i):
        box=root/'TE48'/str(i)/'case'
        box.mkdir(parents=True)
        env=s.environment(5)
        env.update(SIM_BENCH_TRACE='1',SIM_REPLAY_SHARD=str(i),SIM_TWIN_TASK='put_object_cabinet')
        env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
        t=time.monotonic()
        s.bound([s.AP,'-uB',HERE/'sim_trial_twin.py','TE',box,'pool'],env,s.B/'rpent',box/'twin.log',1320,5)
        ref=root.parent/'accel60/TE/repeat'/str(i)/'case'
        rec=s.read(box/'lane-0.json')
        return dict(idx=i,wall=time.monotonic()-t,setup=rec['setup_seconds'],total=rec['seconds'],
                    peak=s.read(box/'twin.memory.json')['sampled_card_peak_mib'],diff=s.compare('TE',ref,box))
    with cf.ThreadPoolExecutor(4)as p:s.save(root/'te.json',list(p.map(one,range(4))))

def monitor(root):
    import json
    from pathlib import Path
    import pynvml as nv
    nv.nvmlInit()
    cards=[nv.nvmlDeviceGetHandleByIndex(i)for i in (5,6)]
    previous=[0,0]
    def mem(g,idx):
        a=nv.nvmlDeviceGetMemoryInfo(g)
        try:
            stat=nv.nvmlDeviceGetUtilizationRates(g)
            row=[a.used>>20,stat.gpu,stat.memory]
            try:
                samples=nv.nvmlDeviceGetProcessUtilization(g,previous[idx])
                if samples:
                    previous[idx]=max(r.timeStamp for r in samples)
                    row.extend([max(r.smUtil for r in samples),max(r.memUtil for r in samples)])
            except Exception:pass
            return row
        except Exception:return [a.used>>20,-1,-1]
    def stall(k):
        return int(Path('/proc/pressure/'+k).read_text().splitlines()[0].split('total=')[1])
    with (root/'resources.jsonl').open('w') as f:
        while not stop.is_set():
            parts=Path('/proc/stat').read_text().splitlines()
            row=[time.time(),[int(x) for x in parts[0].split()[1:9]],stall('cpu'),stall('memory'),stall('io'),
                 [mem(g,i)for i,g in enumerate(cards)],float(os.getloadavg()[0])]
            print(json.dumps(row),file=f,flush=True)
            stop.wait(.8)
    nv.nvmlShutdown()

def more(module,root):
    if (HERE/(module+'.py')).is_file():
        __import__(module).run(root)

if __name__=='__main__':
    root=Path(sys.argv[1])
    twpatch(HERE)
    stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(root,),daemon=True)
    thread.start()
    try:
        with cf.ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(job,'TG',wave,root,'TG',16,'TG128'),pool.submit(job,'TE',te,root),
                  pool.submit(job,'actor',actor,root),pool.submit(job,'waves',control,root/'TG128')]
            for j in jobs:j.result()
        job('dojo',more,'sim_reset67',root)
        job('images',more,'sim_pair67',root)
    finally:
        stop.set()
        thread.join(6)
