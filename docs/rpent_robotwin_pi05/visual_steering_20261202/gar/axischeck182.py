"""CPU-only validation of both vision branches on the original first image and fixed action proposals."""
from rgbtest182 import OUT,AXIS,A,V,axis_cases,read,save,together,engine,CameraControl,AxisControl
from pathlib import Path
import os,sys,resource,tempfile,traceback
from types import SimpleNamespace
import numpy as np

def run():
    from sim_cpu79 import prepare_physics
    prepare_physics()
    from contact182 import init,close,rootof,key,inputs,Arm,modify
    from vision181 import rail
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['VK_DRIVER_FILES']=='/dev/null'
    sim=init()
    axis_cases()
    plan=together(True)
    rows=read(AXIS/'ledger.json')
    assert len(plan['lanes'])==24 and sum(map(len,plan['lanes']))==125
    cases={key(r):r for r in read(V/'scan.json')}
    old={r['tag']:r for r in read(OUT/'ledger.json')}
    projected=read(A/'projected182.json')
    current={r['tag']for r in read(A/'pads182.json')['rows']if r['step']=='original'}
    assert current=={r['tag']for r in rows if r['source']=='turn'}
    # Only the calibrated kinematic chain is used by the IK solver.
    ep=sim['restore'](rows[0]['seed'])
    labels=[]
    previous=[]
    try:
        with tempfile.TemporaryDirectory(dir=A)as tmp:
            for r in rows:
                tag=r['tag']
                scene=rootof(cases[tag]);cam=read(scene/'initial.json')['camera']
                head,wr,q,cmd=inputs(scene,0)
                assert AxisControl.use(head,engine(),cam,cmd)==(tag in current)
                assert CameraControl.use(head,engine(),cam,cmd)==(old[tag]['source']=='turn')
                if tag not in current and old[tag]['source']!='resume':continue
                c=SimpleNamespace(step=0,task=ep.task,meta=cam,out=Path(tmp))
                for cls in (CameraControl,AxisControl):
                    row=r if cls==AxisControl else old[tag]
                    if row['source']not in ('turn','resume'):continue
                    control=cls(c)
                    control.channel=5+['normal','fast','careful','lift_high'].index(r['style'])
                    c.step=0
                    control.plan(dict(views={'head':{'rgb':head}}),4)
                    _,_,u=control.consider({},{'states':[q],'wrist_images':[wr]},None,cmd)
                    if row['source']=='resume':
                        if row['release']>=100:
                            c.step=row['release']//100*100
                            h,l,state,a=inputs(scene,c.step)
                            control.plan(dict(views={'head':{'rgb':h}}),4)
                            control.consider({},{'states':[state],'wrist_images':[l]},None,a)
                        assert control.events[-1]['opening']==row['release'],tag
                    elif cls==AxisControl:
                        assert control.events[0]['turned']and control.events[0]['opening']is None
                        assert np.array_equal(u[:,6:],cmd[:,6:]) and u.shape==cmd.shape
                        turn=read(A/'ray-tests'/tag/'turn.json')
                        assert turn['valid'] and turn['held'] and turn['deg']==control.events[0]['yaw']
                    else:assert control.events[0]['turned']
                    (labels if cls==AxisControl else previous).append(dict(case=tag,decisions=control.events))
        assert len(labels)==80 and len(previous)==45
        assert previous==read(OUT/'checks.json') or {x['case']:x['decisions']for x in previous}=={x['case']:x['decisions']for x in read(OUT/'checks.json')}
        save(AXIS/'checks.json',labels)
        print('checked',len(rows),len(labels),len(previous),flush=True)
    finally:close(ep)

if __name__=='__main__':
    os.nice(13);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:run();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
