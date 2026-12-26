"""Exercise the generated run config, live scheduler and real retention routines without GPUs or model weights."""
import sys,os,tempfile,json,math
from pathlib import Path
from unittest.mock import patch
from budget182 import JOINT,JOINT_PARTS,JOINT_PASSES,position90,saved
from build182 import A,W,build,read,write
from locality182 import divisions
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    h=build(32,12,'budget-test')
    write(h/'active159.json',dict(part=0,map=str(W/'smoke/active/32-0/slots.npy')))
    sys.path.insert(0,str(h))
    import train142 as tr
    import style_data152 as ds
    import storage159 as st
    import torch
    from rlinf.hybrid_engines.fsdp.utils import get_lr_scheduler
    edges=divisions(JOINT,JOINT_PARTS).astype(int).tolist()
    assert edges[0]==0 and edges[-1]==JOINT and edges[JOINT_PARTS//2]==JOINT//JOINT_PASSES
    # Reuse real sample metadata for the CPU config. Only the draft schedule and part id are temporary.
    with patch.object(ds,'edges',lambda width:edges):
        for part in range(JOINT_PARTS):
            write(h/'active159.json',dict(part=part,map=str(W/'smoke/active/32-0/slots.npy')))
            job,c=tr.prepare('check')
            a=c.actor;opt=a.optim
            assert opt.total_training_steps==JOINT and c.runner.max_steps==edges[part+1]
            assert ds.block(edges[part],32)==ds.block(edges[part+1]-1,32)==part
            assert c.runner.save_interval==500 and a.model.openpi.action_horizon==a.model.num_action_chunks==160
            assert a.model.openpi.train_expert_only and a.micro_batch_size==16 and a.global_batch_size==32
    assert opt.lr_warmup_steps==1000 and opt.min_lr==2.5e-6 and opt.lr==2.5e-5
    keep=list(a.gar_keep)
    assert keep==[JOINT,position90('joint')]
    def new():
        optimizer=torch.optim.SGD([torch.nn.Parameter(torch.ones(1))],lr=opt.lr)
        sched=get_lr_scheduler(opt.lr_scheduler,optimizer,opt.lr_warmup_steps,opt.total_training_steps,
            num_cycles=opt.num_cycles,min_lr=opt.min_lr)
        return optimizer,sched
    one,s=new();indices=[0,1000,15000,50000,100000,150000,180000,200000]
    curve={}
    for k in range(JOINT+1):
        pred=(opt.lr*((k+1)/1001) if k<1000 else
            opt.min_lr+(opt.lr-opt.min_lr)*.5*(1+math.cos(math.pi*k/JOINT)))
        measured=opt.lr*s.lr_lambdas[0](k)
        assert abs(pred-measured)<1e-18
        if k in indices:curve[k]=measured
    rebuild=0
    for k in range(0,JOINT+1,500):
        state=s.state_dict();state['last_epoch']=k;state['_step_count']=k+1
        state['_last_lr']=[opt.lr*s.lr_lambdas[0](k)]
        two,v=new();v.load_state_dict(state);two.param_groups[0]['lr']=state['_last_lr'][0]
        two.step();v.step()
        assert v.last_epoch==k+1 and v.get_last_lr()[0]==opt.lr*s.lr_lambdas[0](k+1)
        rebuild+=1
    tests=[];verified=0;negatives=0
    with patch.object(st,'GUIDED',tr.JOB),patch.object(st,'EVERY',10**6):
        for low in (155000,position90('joint'),JOINT):
            with tempfile.TemporaryDirectory(dir=A)as tmp:
                fixture=Path(tmp).resolve()/tr.JOB
                assert saved(fixture,'joint')==0
                for k in range(500,JOINT+1,500):
                    path=st.path(fixture,k)
                    for name in (st.WEIGHTS,*st.SHARDS):
                        f=path/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b'fixture')
                        with f.open('ab')as fd:fd.truncate(1_000_001)
                    write(path/st.FULL,dict(stage=tr.JOB,step=k))
                    write(path/st.POLICY,dict(kind='full',step=k,gar_guided=True))
                    loss=0. if k==low else 1+abs(k-100000)
                    rec=st.commit(fixture,k,loss,keep,a.gar_parent)
                    assert rec['full']==[k] and not rec['pending']
                    assert saved(fixture,'joint')==k
                    verified+=1
                    if k in (100500,180000,199500,JOINT):
                        try:saved(fixture,'single')
                        except ValueError:negatives+=1
                        else:raise AssertionError('single budget')
                    if k in (100000,180000,199500):
                        with f.open('ab')as fd:fd.truncate(80)
                        try:saved(fixture,'joint')
                        except ValueError:negatives+=1
                        else:raise AssertionError('short shard')
                        with f.open('ab')as fd:fd.truncate(1_000_001)
                better=100000 if low in keep else low
                assert rec['evaluation']==[JOINT,better,position90('joint')]
                assert set(rec['inference'])=={better,position90('joint')}
                tests.append(dict(minimum=low,selected=rec['evaluation']))
    assert verified==3*JOINT//500 and negatives==21
    report=dict(resume_receipts=verified,expected_rejections=negatives,steps=JOINT,curves=curve,lr_checks=JOINT+1,scheduler_fixtures=rebuild,
                edges=edges,rotation_tests=tests,saves=len(tests)*JOINT//500,smoke_registry=True,
                batch=a.global_batch_size,per_gpu=a.micro_batch_size)
    write(A/'tested200.json',report);print(report,flush=True)
if __name__=='__main__':main()
