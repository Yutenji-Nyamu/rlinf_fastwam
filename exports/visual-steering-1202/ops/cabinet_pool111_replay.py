"""Restart the pull using the existing GAR handle estimate and demonstration.
Call from CPU replay with demo zero and the calibration from vision107.
"""
import json
from pathlib import Path
import numpy as np
from cabinet_release75 import action_plan
from vision107 import DrawerRGB
from right_open import right_open


def redo(sim, seed, folder, reference, ref_x, calibration, cut, duration, repick=False, alignment=True, ramp=1):
    cmds=action_plan(folder)
    with np.load(folder/'scorer.npz') as f:
        truth=f['step_xyz_tcp_grip_qpos']
    cam=json.loads((folder/'initial.json').read_bytes())['camera']
    with np.load(folder/'input-0000.npz') as x:
        center_x=DrawerRGB(x['head'],cam,calibration).initial[0]
    ep=sim['restore'](seed)
    task=ep.task
    points=sim['points']
    initial=points(task)
    grip=sim['touched'](task,[task.object,task.cabinet])
    ik=sim['restore'](seed)
    opening=right_open(ik.task.robot,center_x,ref_x,reference)
    err=0.
    event_log=folder/'slot-events.json'
    logged=json.loads(event_log.read_bytes()).get('contacts',[]) if event_log.exists() else []
    logged=logged if len(logged)>=cut else []
    state_err=0.
    contacts_diff=0
    prev_max=0.
    for i,cmd in enumerate(cmds[:cut]):
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        err=max(err,float(abs(points(task).ravel()-truth[i,1:7]).max()))
        st=ep.env._robot_state(ep.sub)
        row=np.r_[st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
        state_err=max(state_err,float(abs(row-truth[i,7:]).max()))
        if logged:contacts_diff+=int(np.any(grip().diagonal()!=logged[i]))
        prev_max=max(prev_max,float(initial[1,1]-points(task)[1,1]))
    assert err<1e-5 and state_err<1e-5 and contacts_diff==0,(err,state_err,contacts_diff)
    details={'logged_contacts':bool(logged),'peak_before_mm':round(1000*prev_max,2),
             'cut_contact':int(grip()[0,0]),'cut_jaw':round(float(st['left_gripper']),4)}
    if not repick and (details['cut_contact']!=3 or prev_max>=.125):
        return dict(won=False,excluded='already_opened' if prev_max>=.125 else 'not_held',
                    prefix_error=err,state_error=state_err,contacts_diff=contacts_diff,**details)
    if repick:
        from grasp108 import pick_target,reach
        q=cmds[cut-1].astype(np.float64)
        for old in cmds[cut-duration-1:cut-1][::-1]:
            q[:6]=old[:6]
            task.take_action(q.copy(),action_type='qpos')
        pos=points(task)[0].copy()
        retreat_mm=round(1000*float(np.linalg.norm(pos-initial[0])),1)
        tip=pick_target(task.object,pos[:2])
        motion=list(reach(ik.task.robot,q,tip,reference[60][:6]))
        for step in motion[:64]:
            q=step.copy()
            task.take_action(q.copy(),action_type='qpos')
        picked=grip()[0,0]==3
        route=opening
    else:
        q=cmds[cut-1].astype(np.float64)
        route=[]
        for j in range(1,duration+1):
            y=j/duration
            a=q[7:] + (opening[0]-q[7:])*(3*y*y-2*y*y*y)
            a[6]=min(1.,q[13]+.08*j)
            route.append(a)
        route.extend(opening)
    contact=0
    for v in route:
        q[7:]=v
        task.take_action(q.copy(),action_type='qpos')
        contact+=int(grip()[1,1]==3)
    xyz=points(task)
    travel=float(initial[1,1]-xyz[1,1])
    result=dict(seed=seed, state_error=state_err, contacts_diff=contacts_diff,alignment=alignment,ramp=ramp,cut=cut,return_steps=duration, prefix_error=err, contact_steps=contact,
                opened=travel>=.125, drawer_mm=round(travel*1000,1),left_contact=int(grip()[0,0]),
                left_movement_mm=round(float(np.linalg.norm(xyz[0]-truth[cut-1,1:4]))*1000,2),
                won=bool(task.eval_success))

    from drawer_tools import functions
    from fixed_policy import observe, Placement, may_open
    class Aligned(Placement):
        def check(self,obs):
            d=obs['xyz'][0]-obs['xyz'][1]
            if self.open is None and (may_open(obs) or (self.i>=35 and obs['contacts'][0,0]==3 and obs['blocked'] and abs(d[0])<.025 and -.03<d[1]<.025 and .11<d[2]<.20)):
                self.open=self.i+1
            super().check(obs)
    fk,solve=functions(ik.task.robot)
    def state():
        return observe(task,ep.env._robot_state(ep.sub),points(task),grip())
    obs=state()
    count=cut+duration+len(opening)
    if repick:
        count+=64
        result.update(retreat_mm=retreat_mm,picked=bool(picked))
    try:
        target=obs['left'].copy()
        dz=max(0., .16-(xyz[0,2]-initial[0,2]))
        if dz>0:
            target[2]+=dz
            dest=solve('left',target,obs['L'])
            cmd=obs['q']
            for j in np.linspace(obs['L'],dest,27)[1:]:
                cmd[:6]=j
                task.take_action(cmd.copy(),action_type='qpos')
                count+=1
            obs=state()
        result['rise_mm']=round(float(1000*(obs['xyz'][0,2]-initial[0,2])),1)
        ctrl=(Aligned if alignment else Placement)(obs,initial,fk,solve)
        ctrl.ramp=ramp
        for k in range(100):
            cmd=ctrl.step(obs)
            task.take_action(cmd.copy(),action_type='qpos')
            count+=1
            obs=state()
            if task.eval_success:
                break
        result.update(end_mm=(1000*(obs['xyz'][0]-obs['xyz'][1])).round(2).tolist(),release=ctrl.open)
    except Exception as exc:
        result['issue']=str(exc)[:100]
    result.update(won=bool(task.eval_success),steps=count)
    if result['won']:
        result['after']=[]
        for step in range(1,201):
            task.robot.set_gripper(1.,'left')
            task.scene.step()
            if step in (50,100,200):
                a,b=points(task)
                result['after'].append(dict(frame=step, inside=bool(task.check_success()),
                                       d=np.round(1000*(a-b),2).tolist(),finger=int(grip()[0,0])))
    return dict(result,**details)


import hashlib

from cabinet_slots import Drawer
from cabinet_regrasp_slots import RecoveryRoute


def annotate(sim, folder, reference, ref_x, calibration, seed, cut, duration, branch):
    repick=branch=='left'
    rec=[]
    markers={}
    def restore(s):
        ep=sim['restore'](s)
        task=ep.task
        initial=sim['points'](task)
        fingers=sim['touched'](task,[task.object,task.cabinet])
        act=task.take_action
        route=RecoveryRoute(*initial)
        route.decided=route.active=True
        drawer=Drawer('left')
        drawer.transition(cut,'open','retry_pull')
        def gather(cmd,*args,**kwargs):
            before=ep.env._robot_state(ep.sub)['qpos_target14']
            out=act(cmd,*args,**kwargs)
            state=ep.env._robot_state(ep.sub)
            rec.append((np.array(before,dtype=np.float32),np.array(cmd,dtype=np.float32),np.array(state['qpos_target14'],dtype=np.float32)))
            t=len(rec)
            if t>cut and 'stop' not in markers:
                xy=sim['points'](task)
                bits=fingers()
                g=state['left_gripper']
                h=state['right_gripper']
                tip=state['left_tcp_pose'][:3]
                travel=initial[1,1]-xy[1,1]
                if bits[0,0]==3 and g<=.5:markers.setdefault('left_pinch',t)
                if bits[1,1]==3 and h<=.5:markers.setdefault('right_pinch',t)
                if travel>=.125:markers.setdefault('open125',t)
                if repick:
                    done=route.observe(t,xy[0],xy[1],tip,g,bits[0,0]==3)
                else:
                    drawer.advance(t,g,h,tip,state['right_tcp_pose'][:3],obj=xy[0],
                                   travel=travel,contacts=(bits[0,0],bits[1,1]))
                    done=drawer.active=='place'
                if done:
                    markers.update(stop=t,reason=(route if repick else drawer).events[-1]['kind'],
                                   drawer_mm=round(float(travel*1000),2),
                                   lift_mm=round(float(1000*(xy[0,2]-initial[0,2])),2),
                                   bits=[int(bits[0,0]),int(bits[1,1])])
            return out
        task.take_action=gather
        return ep
    result=redo(dict(sim,restore=restore),seed,folder,reference,ref_x,calibration,cut,duration,repick=repick)
    st,cmds,act=map(np.stack,zip(*rec))
    act[:cut]=cmds[:cut]
    stop=markers.get('stop',cut)
    def digest(arr):
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    return dict(seed=seed,arm=branch,source=folder.parents[2].name,cut=cut,retreat=duration,events=markers,
                supervision=[cut,stop],count=stop-cut,total=len(rec),prefix_error=result['prefix_error'],
                state_error=result['state_error'],contacts_error=result['contacts_diff'],native=result['won'],
                prior_open_mm=result['peak_before_mm'], cut_contact=result['cut_contact'], cut_jaw=result['cut_jaw'],
                contacts_logged=result['logged_contacts'], excluded=result.get('excluded'), issue=result.get('issue'),
                stable=bool(result.get('after')) and all(a['inside'] and a['finger']==0 for a in result['after']),
                prefix_sha256=digest(act[:cut]),teacher_sha256=digest(act[cut:stop]),
                command_delta=round(float(abs(cmds[cut:stop]-act[cut:stop]).max()),8) if stop>cut else None,
                max_act_state_error=round(float(abs(st[cut+1:stop]-act[cut:stop-1]).max()),8) if stop>cut else None)


def tasks(history):
    # One recorded prefix per physical history. Use the best arm for 892.
    best='joint93-mix108b-36000-40000-34500'
    chosen={}
    for r in history:
        for q in r['hits']:
            h=q['history']
            if h not in chosen or chosen[h][4]!=best:
                chosen[h]=(q['seed'],q['cut'],35,'right',r['tag'])
    return [(70,37,16,'left',best),(964,37,16,'left',best),(819,51,16,'left',best)]+list(chosen.values())


if __name__=='__main__':
    import os,sys
    from cabinet_preview75 import api
    import vision107
    sim=api()
    ref=dict(json.loads(Path(sys.argv[1]).read_bytes()))[0]
    hist=json.loads(Path(sys.argv[2]).read_bytes())
    calibration=json.loads(Path(vision107.__file__).with_suffix('.json').read_bytes())['calibration']
    x=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['by_seed']['0']['initial_xyz'][1][0]
    for seed,cut,duration,arm,tag in tasks(hist)[int(sys.argv[3])::int(sys.argv[4])]:
        folder=sim['EVALUATION']/f'cabinet-{tag}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
        row=annotate(sim,folder,ref,x,calibration,seed,cut,duration,arm)
        print(json.dumps(row),flush=True)
    os._exit(0)
