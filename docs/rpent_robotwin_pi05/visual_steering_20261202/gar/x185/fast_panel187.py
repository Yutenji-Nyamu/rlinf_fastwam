"""Use the first released card only during the remainder of the X arm of the formal run."""
from pathlib import Path
from collections import deque
import os,time,json,subprocess
d=Path(__file__).resolve().parent
folder=d/'fast_panel'
src=d.parents[2]/'handoff182/poolplus186/full/x186'
def jobs():
    seeds=[[int(z['seed'])for z in json.loads((src/f'eval/step-050000/scores/core-{t}.json').read_bytes())['rows']] for t in range(5)]
    assert all(len(set(k))==len(k)==48 for k in seeds)
    return deque((t,index,k[index]) for index in range(1,48)for t,k in enumerate(seeds))
class Screen:
    def __init__(self,ev):
        self.ev=ev
        self.active={}
        self.disabled=False
        self.srv=None
        self.w=ev.w
        self.pending=None
    def close(self):
        self.disabled=True
        for p in [*self.active,self.srv]:
            if p is not None and p.poll() is None:p.terminate()
        for p in [*self.active,self.srv]:
            if p is not None:self.w.end(p)
        self.active.clear()
        self.srv=None
    def tick(self,root,queue,services):
        if self.disabled:return
        try:
            if 'x' not in services:
                self.close();return
            if 'pi' in services:return
            flag=root/'card5.released'
            if not flag.is_file():return
            if self.pending is None:
                if not queue:return
                release=self.w.read(flag)
                assert release['side']=='pi'and not release['pilot']
                if len(list((root/'live').glob('*-pi/result.json')))!=240:return
                if time.time()-release['time']<3:return
                check=subprocess.check_output
                u,m=check(['nvidia-smi','-i','5','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(', ')
                if int(m)>=512 or check(['nvidia-smi','-i','5','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5).strip():
                    self.disabled=True;return
                scope=self.w.read(Path(self.w.environment(5)['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
                assert scope['gpu_uuid']==u and scope['physical_gpu']==5
                self.pending=jobs()
                folder.mkdir(exist_ok=True)
                self.sock=Path(os.environ['X185_SOCKET'])/'5'
                assert not self.sock.exists()
                self.rev=self.w.read(d/'independent.json')['step-050000.pt']['sha256']
                assert self.rev==self.w.read(root.parent/'bank.json')[1]['ckpt']
                self.start=time.time()
                self.srv=self.ev.parallel(src/'run/step-050000.pt',self.rev,None,5,'infer185.py',folder/'service5.log')
                return
            if self.srv.poll() is not None:raise RuntimeError('screen service exited')
            if not self.sock.is_socket():
                if time.time()-self.start>240:raise RuntimeError('screen not ready')
                return
            for p,(key,f,when) in list(self.active.items()):
                if p.poll() is None and time.time()-when<400:continue
                self.w.end(p)
                del self.active[p]
                print(time.ctime(),'fast diagnostic',key,p.returncode,f.is_file(),flush=True)
            if not self.pending and not self.active:self.close();return
            if not queue or len(self.active)>=6:return
            while self.pending:
                t,j,s=self.pending.popleft()
                target=folder/str(t)/str(s)/'result.json'
                if target.exists():
                    rec=self.w.read(target)
                    assert rec['checkpoint']==self.rev and rec['seed']==s and rec['space']=='fast187'
                    continue
                cfg=self.w.environment(5)
                cfg.update(SIM_TWIN_TASK=self.w.TASKS[t],X185_SOCKET=str(self.sock.parent),
                           SOLVER_CACHE_VERIFIED=str(self.ev.M.parents[2]/'solver-cache-verified.json'))
                cfg['PYTHONPATH']+=os.pathsep+str(self.ev.M/'multi181')
                worker=self.w.launch(True,[self.w.AP,'-Bu',d/'once_live187.py',str(t),str(j)],cfg,folder/f'{t}-{s}.log')
                self.active[worker]=((t,s),target,time.time())
                break
        except InterruptedError:raise
        except Exception as e:
            print('screen separated from main:',repr(e),flush=True)
            self.close()
