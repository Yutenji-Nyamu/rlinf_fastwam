"""Replay logged dual-X5 commands through the installed CPU controller, stopping at
PhysX target setters. Start and end joint observations are recorded. Intermediate
readbacks are deterministic test data. No simulation or graphics driver is loaded.
"""
import ast,json,sys,hashlib,time,statistics
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import torch,numpy as np,yaml
from sim_joint88 import bind

S=Path(__file__).resolve().parents[1]/'size-ranking-1207/sim-261214'
P=json.loads((Path.home()/'deployment-20261204/bottle-terminal-fp32-56/plan.json').read_bytes())
TOOLS=Path(P['training_source'])/'tools/dojo_grpo'
DR=Path(json.loads((S/'accel65/live65/1/case/native.json').read_bytes())['repo'])
RUN=DR/'env/robot_manager'
CONFIG=yaml.safe_load((DR/'Assets/Robots/x5/robot_config.yml').read_text())
assert CONFIG['arm_joints_name']==['joint'+str(i)for i in range(1,7)]
assert CONFIG['gripper_joints_name']==['joint7','joint8'] and CONFIG['gripper_move']['sign']==1
DIMS=json.loads((DR/'env_cfg/robot/_robot_info.json').read_bytes())['dual_x5']


def implementation(train):
    scope=dict(torch=torch,deepcopy=deepcopy,np=np,print=lambda *a,**kw:None,_CONTROL_STATE_REUSE=True)
    def compile_file(file,src):
        exec(compile(src,str(file),'exec'),scope)
    def load(path,keep,cls=None,parent=None):
        tree=ast.parse(path.read_text())
        if cls:
            value=next(i for i in ast.walk(tree)if isinstance(i,ast.ClassDef)and i.name==cls)
            value.body=[f for f in value.body if isinstance(f,ast.FunctionDef) and f.name in keep]
            value.bases=[]
            if parent:value.bases=[ast.Name(id=parent,ctx=ast.Load())]
            tree.body=[value]
        else:tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef)and f.name in keep]
        compile_file(path,ast.fix_missing_locations(tree))
    p=RUN/'control_manager.py'
    compile_file(p,p.read_text())
    load(DR/'XPolicyLab/utils/process_data.py',['unpack_robot_state','_get_state_keys','_validate_config'])
    load(RUN/'robot_manager.py',['process_name','restore_name','get_joint','get_end_effector_real_val',
        'control_robot','get_robot_obs_name','get_robot_by_gripper_name'],'RobotManager')
    scope['Base']=type('Base',(),dict(step=lambda self,meta_control_list:self.robot_manager.control_robot(meta_control_list)))
    load(DR/'src/eval_client/eval_env.py',['step','get_action_type','take_action_batch','validate_action_dict',
        'have_empty','get_control_empty','process_control_info'],'EvalEnv','Base')
    if train:
        path=TOOLS/'training_control_methods.py'
        compile_file(path,path.read_text())
        for k in ['get_joint','get_end_effector_real_val','control_robot']:setattr(scope['RobotManager'],k,scope[k])
    return NS(**{k:scope[k]for k in ('RobotManager','EvalEnv','ControlManager','MetaControl','unpack_robot_state')})


def observations(route,shard,stress):
    root=S/'accel67'/route/str(shard)
    with np.load(root/'case/worker/observations.npz')as f,np.load(root/'tape.npz')as tape:
        actions=tape['actions']
        assert np.array_equal(f['actions'],actions)
        begin=f['0_states'].astype(np.float32)
        end=f['50_states'].astype(np.float32)
    n=actions.shape[0]
    assert actions.shape==(n,50,14)
    if stress:
        rng=np.random.default_rng(586)
        actions=actions.copy()
        actions[:,:,[6,13]]=rng.choice([-.1,0.,.2,.49,.5,.8,1.,1.1],size=(n,50,2))
    # Unequal readings at successive substeps force the clamp to be recomputed.
    observed=np.concatenate([begin[:,None],actions],axis=1)
    mat=(observed[:,:-1,None]+(observed[:,1:]-observed[:,:-1])[:,:,None]*
         np.linspace(0,.9,10,dtype=np.float32)[None,None,:,None]).reshape(n,500,14)
    mat=np.concatenate([mat,end[:,None]],1)
    if stress:
        mat[:,1:-1,[6,13]]=rng.uniform(0,1,(n,499,2))
    readings=[]
    low,high=CONFIG['gripper_scale']
    for j in (0,7):
        jaw=mat[:,:,j+6:j+7]*(high-low)+low
        readings.append(torch.from_numpy(np.concatenate([mat[:,:,j:j+6],jaw,jaw],2).transpose(1,0,2).copy()))
    return actions,readings


def rollout(runtime,config,mode,stress=False,check=True,profile=False):
    actions,readings=config
    width=len(actions)
    sig=hashlib.sha256()
    m=runtime.RobotManager()
    env=runtime.EvalEnv()
    handles=[0,0,0]
    class Arm:
        def __init__(self,k):
            self.k=k
            self.data=NS(joint_pos=readings[k][0])
        def record(self,n,a,joint_ids,env_ids):
            if check:
                assert a.dtype==torch.float32 and env_ids.dtype==torch.int32
                assert a.shape==(len(env_ids),len(joint_ids))
                sig.update(bytes([self.k,n,len(env_ids),len(joint_ids),*joint_ids]))
                sig.update(env_ids.numpy().tobytes())
                sig.update(a.numpy().tobytes())
                handles[1]+=1
                handles[2]+=a.numel()
        def set_joint_position_target(self,a,**kw):self.record(0,a,**kw)
        def set_joint_velocity_target(self,a,**kw):self.record(1,a,**kw)
    m.num_envs=width
    m.scene=NS(num_envs=width)
    m.sim=NS(sim=NS(device='cpu'))
    m.robot_list=[NS(type='target',robot_type='arm',ee_type='gripper',arm_name=side+'_arm',
        gripper_name=side+'_ee',gripper_scale=CONFIG['gripper_scale'],gripper_move=CONFIG['gripper_move'],
        arm_joint_indices=list(range(6)),gripper_joint_indices=[6,7])for side in ('left','right')]
    m.robot_key=[Arm(0),Arm(1)]
    m.control_manager=runtime.ControlManager(width,m)
    if mode in ('motor','shape-motor'):
        from sim_template80 import bind_motor
        bind_motor(m,mode,runtime.MetaControl)
    elif mode!='reference':bind(m,runtime.MetaControl,mode)
    def tick(render=False):
        assert not render
        handles[0]+=1
        for k in range(2):m.robot_key[k].data.joint_pos=readings[k][handles[0]]
    env.robot_manager=m
    env.take_action_cnt=[0]*width
    env.step_lim=700
    env.num_envs=width
    env.end_flag=[False]*width
    env.obs_manager=NS(collect_interval=10)
    env.reward_manager=NS(step=lambda **kw:None)
    env.is_episode_end=lambda:None
    env.robot_action_dim_info=DIMS
    env.physx_monitor_enabled=False
    env.sim_step=tick
    parts={}
    def record(x,attr,label):
        fn=getattr(x,attr)
        def timer(*a,**kw):
            t=time.perf_counter()
            result=fn(*a,**kw)
            parts[label]=parts.get(label,0.)+time.perf_counter()-t
            return result
        setattr(x,attr,timer)
    if profile:
        record(env,'process_control_info','interpolate')
        record(m.control_manager,'pop','read_limit')
        record(m,'control_robot','to_targets')
    t=time.perf_counter()
    active=list(range(width))
    for j in range(50):
        if stress:active=[i for i in range(width)if (i+j)%3] if j<35 else [j%width]
        controls=[runtime.unpack_robot_state(actions[i,j],'joint',DIMS,source_type='obs') for i in active]
        env.take_action_batch(controls,env_idx_list=active)
        if check:
            for state in m.control_manager.prev_control:
                for key,k in sorted(state.items()):
                    sig.update(key.encode())
                    for attr in ('position','velocity'):
                        sig.update(np.asarray(k[attr],np.float64).tobytes())
    seconds=time.perf_counter()-t
    assert handles[0]==500 and (not check or handles[1]==3000)
    if profile:parts['remaining']=seconds-sum(parts.values())
    return dict(digest=sig.hexdigest(),seconds=seconds,parts=parts,steps=handles[0],setters=handles[1],values=handles[2])


def bench(out):
    out.mkdir()
    torch.set_num_threads(1)
    modes=['reference','read','pack','pair']
    report={}
    for r in ('DG','DE'):
        real=implementation(r=='DG')
        report[r]=table={}
        for stress,shard in [(False,k)for k in range(4 if r=='DG'else 2)]+[(True,0)]:
            data=observations(r,shard,stress)
            key='edge' if stress else str(shard)
            table[key]=rows={}
            for mode in modes:
                row=rollout(real,data,mode,stress)
                rows[mode]=row
                assert row['digest']==rows['reference']['digest'],(r,key,mode)
            print(r,key,'ok',rows['reference']['values'],flush=True)
            (out/'audit.json').write_text(json.dumps(report))
        sample=observations(r,0,False)
        table['timing']=timing={k:[]for k in modes}
        table['profile']={k:rollout(real,sample,k,check=False,profile=True)['parts'] for k in modes}
        for i in range(4):
            order=modes if not i%2 else modes[::-1]
            for k in order:timing[k].append(rollout(real,sample,k,check=False)['seconds'])
            print(r,i,[round(statistics.median(v),4)for v in timing.values()],flush=True)
        (out/'summary.json').write_text(json.dumps(report))
    print('passed',flush=True)


if __name__=='__main__':bench(Path(sys.argv[1]))
