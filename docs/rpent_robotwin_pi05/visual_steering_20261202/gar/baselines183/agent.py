"""Closed physical loop for PEAR (delta) and Fast-RUA (restricted numeric motion API)."""
from pathlib import Path
import argparse,json,subprocess,sys,os,time,gc,traceback
import numpy as np
import rtcase as rt
from physical import Episode,save,encode
from command183 import parse_code,parse_delta,pear_dict,pear_values
from ruaprompt import request,system

def worker_env(a):
    remove=('LD_PRELOAD','VK_DRIVER_FILES','VK_ICD_FILENAMES','RLINF_OPENDW_GPU_SCOPE_MANIFEST','PYTHONHOME','PYTHONPATH')
    env={k:v for k,v in os.environ.items() if k not in remove}
    env.update(PYTHONPATH=os.pathsep.join([str(a.prefix/'qfix'),str(a.prefix/'q5'),str(a.source/'ora')]),
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',HF_HOME=str(a.prefix/'cache'),
            OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',
            TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
    if not a.live:env['CUDA_VISIBLE_DEVICES']=''
    return env

class Network:
    def __init__(self,a,program=None,extra=()):
        self.a=a
        script=Path(__file__).with_name(program or 'dialog.py')
        cmd=[a.python,'-Bu',script,a.prefix/'models'/a.model,'cuda:0' if a.live else 'cpu',*extra]
        self.worker=subprocess.Popen(cmd,env=worker_env(a),text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1)
    def ask(self,**obj):
        print(json.dumps(obj,default=encode),file=self.worker.stdin,flush=True)
        for line in self.worker.stdout:
            if line.startswith('ANS183 '):return json.loads(line[7:])
            print(line.rstrip(),flush=True)
        raise RuntimeError('policy stopped')
    def close(self):
        if self.worker.poll() is not None:return
        self.worker.stdin.close()
        try:self.worker.wait(20)
        except subprocess.TimeoutExpired:self.worker.terminate();self.worker.wait(8)

def options():
    parser=argparse.ArgumentParser()
    for key in ('data','source','root','prefix','python'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--model',choices=('fast','pear','ora'),required=True)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--modes',nargs='+',default=['raw','calibrated'])
    parser.add_argument('--sample',type=int,default=0)
    parser.add_argument('--turns',type=int,default=18)
    parser.add_argument('--effort',choices=('off','low','medium','xhigh'),default='off')
    parser.add_argument('--speed',type=float,default=.86)
    return parser
def start(a):
    if a.live:
        from size_solver_cache import enable_if_verified
        enable_if_verified(Path(os.environ['SOLVER_CACHE_VERIFIED']))
    else:
        from world182 import init
        init()
    return rt.bank()

def play(a,b,seed,mode,net):
    from calibration import locate
    out=a.root/(mode+'-'+str(seed))
    ep=Episode(b,seed,a.data,out,a.live,a.record)
    try:
        assert mode in ['raw','calibrated','fixtures','landmarks','example']
        geo=locate(ep.frame()[0],a.data/'workcell.npz') if mode!='raw' else None
        sysmsg=system(a.source,a.model,ep.text,geo,'fixtures' if mode in ('landmarks','example') else mode)
        if mode=='example':
            from incontext import demonstration
            sysmsg+=demonstration(a.data/('map1'+a.model),a.model,seed)
        save(out/'setup.json',dict(system=sysmsg,measure=geo,speed=a.speed,effort=a.effort))
        turns=[];feedback='';stall=0;count=0
        for turn in range(a.turns):
            image=a.live or turn==0
            before=len(ep.actions)
            reading=ep.pads()
            before_state=pear_values(reading)if a.model=='pear'else None
            phrase=request(a.model,reading,image,feedback)
            if mode in ('landmarks','example'):
                from landmarks import detail
                phrase+=detail(a.model,reading,geo)
            item=dict(request=phrase)
            if image:
                f=out/f'view{turn:02d}.npz'
                np.savez_compressed(f,rgb=ep.frame())
                item['obs']=f
            turns.append(item)
            batchturns=turns if len(turns)<=8 else [turns[0]]+turns[-7:]
            data=net.ask(system=sysmsg,turns=batchturns,effort=a.effort,
                         limit=1200 if a.effort!='off'else 960 if a.model=='fast'else 320,
                         sample=(a.sample+turn if a.sample else 0))
            answer=data['answer']
            item['answer']=answer
            print('response',a.model,seed,mode,turn,'step',before,'tokens',data['n_out'],'seconds',data['sec'],flush=True)
            used=[];reports=[];feedback=''
            try:
                cmds=parse_code(answer) if a.model=='fast' else [parse_delta(answer)]
                for cmd in cmds:
                    if a.model=='fast' and cmd[2].get('dry_run',False) is True:
                        from command183 import fast_call
                        if cmd[0]!='goto':raise ValueError('only goto accepts dry_run')
                        tape=fast_call(ep.arms,ep.q,cmd[0],*cmd[1],**dict(cmd[2],dry_run=False),speed=a.speed)
                        reports.append('IK reachable, '+str(len(tape))+' steps, no movement made.')
                        continue
                    ep.command(a.model,cmd,a.speed)
                    used.append(cmd);count+=1
                    if ep.stopped():break
            except (ValueError,KeyError,SyntaxError,TypeError,OverflowError,IndexError,ArithmeticError) as ex:
                feedback='Controller: '+str(ex)[:150]+'. Earlier completed calls remain effective.'
            if reports:
                feedback='Dry run: '+' '.join(reports)+' '+(feedback or 'Now issue actual calls with no dry_run argument.')
            ep.log(dry_run=reports,turn=turn,start=before,state=before_state,info=data,request=phrase,commands=used,feedback=feedback)
            print('applied',len(used),'step',len(ep.actions),feedback,flush=True)
            if ep.stopped():break
            stall=stall+1 if before==len(ep.actions) else 0
            if stall>=3:break
            if not feedback:feedback='Command completed. Task is still in progress.'
        return ep.finish(model=a.model,mode=mode,turns=len(turns),commands=count,sample=a.sample,
                      controller='joint IK',step_cap=ep.step_lim)
    finally:ep.close()
def run(a):
    b=start(a)
    net=Network(a)
    try:
        for s in a.seeds:
            for mode in a.modes:
                if play(a,b,s,mode,net):return
                gc.collect()
    finally:net.close()
if __name__=='__main__':
    try:run(options().parse_args());sys.stdout.flush();os._exit(0)
    except Exception:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
