"""Temporarily run iteration113 at a verified cabinet stage-3 save. Resume the original controller."""
import os, sys, json, signal, select, subprocess, fcntl, time, traceback
from pathlib import Path
from size_experiment_queue import B, PY as py
if not __debug__: raise RuntimeError('Run with checks enabled')
py=str(py)
q=B/'size-ranking-1207'
z=q/'cabinet-priority'
exp=z/'iteration113'
attempt=exp / (sys.argv[2] if len(sys.argv)>2 else '.')
assert attempt.parent==exp or attempt==exp
cfg=json.loads((attempt/'handoff.json').read_bytes())
job=Path(cfg['directory'])
launch=job/'launches'/cfg['launch']
target=cfg['target']
folder=job/'checkpoints'/f'global_step_{target}'
def read(path):return json.loads(path.read_bytes())
def save(path,value):
 tmp=path.with_suffix('.next');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def say(*args):print(time.ctime(),*args,flush=True)
def check(pid,start,parent,name):
 p=Path('/proc')/str(pid)
 owner=p.stat().st_uid
 args=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
 stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 assert owner==os.getuid() and int(stat[19])==start and int(stat[1])==parent
 if name=='driver':
  d=read(launch/'driver-identity.json')
  assert d['pid']==pid and d['uid']==owner and d['namespace']=='VisualSteeringSftCabinet' and d['physical_gpus']==[5,6]
  assert str(launch) in args and str(B/'training'/'acceptance_driver.py') in args
 else:
  assert args==[py,'-uB',str(B/'ops'/name)] and (p/'fd/1').resolve()==q/'cabinet-controller.log',args
 return os.pidfd_open(pid)
def done(fd,ms=0):
 p=select.poll();p.register(fd,select.POLLIN);return bool(p.poll(ms))
def verify():
 s=read(q/'queue.json')
 assert s['pid']==cfg['stage'][0] and s['phase']=='grasp' and s['slot']==3 and s['directory']==str(job)
 assert not any(done(h) for h in handles)
 assert job.name=='slot3-grasp-256-adamw' and target%500==0 and 0<target<s['target']
 assert cfg==read(attempt/'handoff.json') and not (attempt/'returned.json').exists()
 assert not (exp/'finished.json').exists()
 assert len(list(exp.glob('*113/seed-*/tape.json')))==10
 assert all((B/'ops'/name).is_file() for name in ['cabinet_train113.py','cabinet_collect113.py'])
def resume():
 with (q/'cabinet-controller.log').open('ab')as f:
  proc=subprocess.Popen([py,'-uB',str(B/'ops'/'size_experiment_queue.py')],env=env,cwd=B,
        stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 say('queue resumed',proc.pid);save(attempt/'returned.json',dict(pid=proc.pid,time=time.time()))
top=check(*cfg['top'],1,'size_experiment_queue.py')
middle=check(*cfg['middle'],cfg['top'][0],'cabinet_priority.py')
stage=check(*cfg['stage'],cfg['middle'][0],'cabinet_stages.py')
driver=check(*cfg['driver'],cfg['stage'][0],'driver')
handles=driver,stage,middle,top
verify()
assert py==(Path('/proc')/str(cfg['driver'][0])/'cmdline').read_bytes().split(b'\0')[0].decode()
assert not (folder/'size_complete.json').exists()
guard=(exp/'handoff.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='5,6',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
         PYTHONPATH=str(B/'training')+':'+str(B/'rlinf'),JAX_PLATFORMS='cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false')
if sys.argv[1]=='check':
 say('ready',folder)
 sys.exit(0)
assert sys.argv[1]=='arm'
say('armed',folder)
while not (folder/'size_complete.json').is_file():
 if done(driver,500) or done(stage):sys.exit('queue changed')
verify()
assert read(folder/'size_complete.json')['step']==target
assert all((folder/name).is_file()for name in ('size_prompt.pt','prompt-rank-0.pt','prompt-rank-1.pt'))
assert max(read(f)['step'] for f in job.glob('checkpoints/*/size_complete.json'))==target
say('complete',target)
# The existing driver's SIGTERM handler cleans up only its isolated namespace.
signal.pidfd_send_signal(driver,signal.SIGTERM)
assert done(driver,155000)
assert all(done(fd,30000) for fd in (stage,middle,top))
say('driver and queue clean')
try:
 assert read(launch/'outcome.json')['cleanup_completed']
 with (q/'owner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  from size_runtime import setting
  capture=str(B/'ops/cabinet_collect113.py')
  train=str(B/'ops/cabinet_train113.py')
  for name,cmd in [('capture',[setting('--pi05-python'),'-Bu',capture,'capture','--cards','5,6']),
                   ('pack',[setting('--pi05-python'),'-Bu',capture,'pack']),
                   ('audit',[setting('--pi05-python'),'-Bu',str(B/'ops/cabinet_collect113_audit.py')]),
                   ('check',[py,'-Bu',train,'check']),('joint',[py,'-Bu',train,'run'])]:
   save(q/'queue.json',dict(stage='cabinet_recovery113',phase=name,task='put_object_cabinet',pid=os.getpid(),
                            time=time.time(),return_to=str(folder),directory=str(exp),cards=[5,6]))
   say('start',name)
   with (exp/(name+'.log')).open('ab') as g:
    subprocess.run(cmd,cwd=B,env=env,stdout=g,stderr=subprocess.STDOUT,check=True)
   say('done',name)
  assert (exp/'selected-joint.json').is_file()
  save(exp/'finished.json',dict(time=time.time(),return_to=str(folder)))
except Exception:
 traceback.print_exc()
 save(attempt/'error.json',dict(time=time.time(),return_to=str(folder)))
 raise
finally:
 resume()
