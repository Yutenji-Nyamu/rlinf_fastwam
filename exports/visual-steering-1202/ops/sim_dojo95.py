"""CPU replay of a real native reward/end path, using saved object and link poses.

The first 50-step tests always use reset and the frame at the block end.
Long traces use the original 50-step spacing and per-lane active masks.
Only the CPU reflection and recorded-state path is imported.
"""
import ast, hashlib, json, os, sys, time, typing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from sim_motor88 import CONFIG, DR, implementation
from sim_dojo94 import sample_batches, timelines
from sim_template80 import bind
import sim_score80 as s


def method(path, cls, name):
    tree=ast.parse((DR/path).read_text())
    ty=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name==cls)
    fn=next(n for n in ty.body if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(vars(typing),deepcopy=deepcopy,np=np,torch=torch)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),path,'exec'),ns)
    return ns[name]


def setup():
    global Layout,Scene,Arm,Eval
    Layout=type('Layout',(),{name:method('env/scene_manager/layout_manager.py','LayoutManager',name)
        for name in ('get_instance_name','get_scene_object','get_instance_bbox_vertices','get_instance_pose')})
    Scene=type('Scene',(),dict(get_objects=method('env/scene_manager/scene_manager.py','SceneManager','get_objects')))
    Arm={k:implementation(k=='DG').RobotManager for k in ('DE','DG')}
    for t in Arm.values():
        for name in ('get_link_pose','get_real_endpose'):
            setattr(t,name,method('env/robot_manager/robot_manager.py','RobotManager',name))
    Eval=type('Eval',(),dict(is_episode_end=method('src/eval_client/eval_env.py','EvalEnv','is_episode_end')))


class Archive:
    def __init__(self,layout,i,j):
        self.layout=layout
        self.i,self.j=i,j

    def _get_object_transform(self):
        q=self.layout.x[self.i,self.j]
        return q[:3],q[3:],'cpu'

    def get_state(self,is_relative):
        return dict(root_pose=torch.from_numpy(self.layout.x[self.i,self.j]))


def load_layout(a,pools):
    n=len(a['ids'])
    scene=Scene()
    lm=Layout()
    lm.scene_manager=scene
    lm.instance_type_by_env=[{}for _ in range(n)]
    lm.object_records_by_type={t:NS(layout_records_by_env=[[]for _ in range(n)],
                             metadata_by_env=[{}for _ in range(n)])
              for t in ('Rigid','Dynamic','Geometry','Articulation','Garment','Fluid')}
    objs={v:[{}for _ in range(n)] for v in ('geometry','rigid')}
    scene._get_object_collections_by_type=lambda kind:{kind:objs[kind]}
    for i,k in enumerate(a['ids']):
        lay=s.read(Path(pools['train' if a['route']=='DG' else 'eval'][k]['scene_layout']))
        rows=[('Rigid',row)for row in lay['Rigid']['bottle']]+[('Geometry',lay['Geometry']['dustbin'][0])]
        for j,(kind,row) in enumerate(rows):
            rec=s.read(DR/'Assets/Object/RoboDojo'/kind/row['category']/f"{int(row['category_idx']):05d}"/'metadata.json')
            name=row.get('inst_name') or row['label']
            assert np.array_equal(a['box'][i][j],rec['geometry']['oriented_bbox']['vertices'])
            lm.instance_type_by_env[i][name]=kind.lower()
            group=lm.object_records_by_type[kind]
            group.metadata_by_env[i][name]=rec
            group.layout_records_by_env[i].append(dict(row,inst_name=name))
            objs[kind.lower()][i][name]=Archive(lm,i,j)
    return lm


def link_batches(root):
    for f in sorted(root.glob('accel6*/*/*/case/worker/input600.npz')):
        worker=f.parent
        indices=[]
        for slot in range(4,8):
            links=s.read(worker/f'layout{slot}'/'links.json')['links']
            indices.append([[i for i,x in enumerate(links) if x.endswith('/robot%d/link6'%k)][0]for k in (0,1)])
        out=[]
        for t in range(0,700,50):
            p=worker/f'input{t}.npz'
            if not p.exists():continue
            with np.load(p) as data:
                value=np.array([data[f'physics{i+4}'][idx][:,[0,1,2,6,3,4,5]] for i,idx in enumerate(indices)])
            assert value.shape==(4,2,7) and np.isfinite(value).all()
            out.append(value)
        yield out


def replay(inputs,mode,challenge=None):
    from bottle_geometry import static_box_reader
    lm,a,seq,links=inputs
    n=len(a['ids'])
    mgr=s.Manager(n)
    parser=mgr.func_parser
    env=Eval()
    env.success=[True]*n
    env.end_flag=[False]*n
    env.num_envs=n
    env.step_lim=700
    env.reward_manager=mgr
    ends=[]
    env.get_obs_batch=lambda env_idx_list,last_frame:ends.extend(env_idx_list)
    parser.env=env
    parser.layout_manager=lm
    robot=Arm['DG' if a['route']=='DG' else 'DE']()
    robot.num_envs=n
    robot.scene=NS(env_origins=torch.zeros((n,3)))
    robot.robot_list=[NS(type='target',arm_name=f'{side}_arm',ee_link_name='link6',gripper_joint_indices=[6,7],
                         gripper_scale=CONFIG['gripper_scale']) for side in ('left','right')]
    robot.robot_key=[NS(body_names=['link6'],data=NS())for _ in range(2)]
    parser.robot_manager=robot
    parser.all_robot_back_to_origin.__func__.__globals__['cal_quat_dis']=quat
    parser.robot_origin_endpose=[{} for _ in range(n)]
    task=object.__new__(s.Task)
    task.reward_manager=mgr
    task.run_reward()
    task.get_score()
    static=a['route']=='DG' or mode in ('static','jaws')
    box=static_box_reader(lm) if static else lm.get_instance_bbox_vertices
    if mode!='native':
        parser.is_A_on_B_bottom=lambda q:s.baseline(parser,q,s.project,box)
    events=[]
    variant='shape' if mode in ('shape','static') else ('jaws' if mode=='jaws' else 'reference')
    bind(mgr,variant,box,s.project,events)
    trace=[]
    seconds=0.
    for j,(x,states,active) in enumerate(seq):
        lm.x=x
        env.take_action_cnt=[700 if challenge is not None and j==len(seq)-1 else j*50]*n
        for k,arm in enumerate(robot.robot_list):
            lo,hi=arm.gripper_scale
            hand=states[:,k*7+6:k*7+7]*(hi-lo)+lo
            if challenge is not None:
                hand=np.full_like(hand,lo+challenge*(hi-lo))
            pos=np.concatenate((states[:,k*7:k*7+6],hand,hand),axis=1)
            robot.robot_key[k].data.joint_pos=torch.tensor(pos,dtype=torch.float32)
            if links is not None:
                robot.robot_key[k].data.body_link_pose_w=torch.tensor(links[0 if challenge is not None else j][:,k:k+1],dtype=torch.float32)
                if j==0:
                    for i in range(n):parser.robot_origin_endpose[i][arm.arm_name]=links[0][i,k].astype('f')
        if links is None:parser.all_robot_back_to_origin=lambda q:False
        tick=time.perf_counter()
        mgr.step(env_idx_list=[i for i in active if not env.end_flag[i]])
        ended=env.is_episode_end()
        seconds+=time.perf_counter()-tick
        trace.append([list(mgr.score_completed_count),list(events[-1][1]),mgr.get_score(),env.end_flag.copy(),env.success.copy(),ended])
    return trace,seconds,len(ends)


def main(out):
    global quat
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    pools=s.runtime(formal,DR)
    setup()
    quat,=s.extract(DR/'utils/transformer.py',['cal_quat_dis'])
    root=out.parents[1]
    groups=dict(DE=[],DG=[],late=[])
    for a,b in sample_batches(root,pools,DR):
        groups[a['route']].append((load_layout(a,pools),a,b,None))
    links=iter(link_batches(root))
    for a,b in timelines(root,pools,DR):
        groups['late'].append((load_layout(a,pools),a,b,next(links)))
    result={}
    for tag,batches in groups.items():
        print(tag,len(batches))
        variants=['reference','shape','jaws'] if tag=='DG' else ['reference','shape','static','jaws']
        verdict=[]
        for mode in ['native']+variants:
            actual=[replay(z,mode) for z in batches]
            traces=[r[0]for r in actual]
            if not verdict:verdict=traces
            assert verdict==traces,(tag,mode)
        synthetic=[]
        if tag=='late':
            for gate in (0.,.79999,.8,.80001,1.):
                check=[]
                for mode in ['native']+variants:
                    traces=[replay(z,mode,gate)[0]for z in batches]
                    if not check:check=traces
                    assert check==traces,(tag,gate,mode)
                assert all(r[-1][-1] for r in check)
                success=sum(sum(r[-1][-2])for r in check)
                synthetic.append(dict(jaw=gate,success=success,stage_count=sum(sum(r[-1][0])for r in check),timeout=sum(len(z[1]['ids'])for z in batches)-success,
                                      trace=hashlib.sha256(repr(check).encode()).hexdigest()))
            print(synthetic)
            assert synthetic[-1]['success']>0 and synthetic[-1]['timeout']>0
        times={m:[]for m in variants}
        for trial in range(4):
            sums={m:0.0 for m in variants}
            for i,z in enumerate(batches):
                for m in variants if (i+trial)%2==0 else variants[::-1]:
                    sums[m]+=replay(z,m)[1]
            for m,v in sums.items():times[m].append(v)
        row=dict(nsource=len(batches),lanes=sum(len(z[1]['ids'])for z in batches),
                active_samples=sum(len(k[2])for z in batches for k in z[2]),
                terminated=sum(x[2]for x in actual),times=times,trace=hashlib.sha256(repr(verdict).encode()).hexdigest())
        if synthetic:row["synthetic"]=synthetic
        print(row)
        result[tag]=row
    (out/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir()
    main(path)
