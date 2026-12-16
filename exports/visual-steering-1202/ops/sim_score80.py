"""Compare native geometry on physical poses and synthetic boundaries, no Kit, policy or device access.

Use the installed task to generate checks and the installed RewardManager to
walk them. Robot predicates are controlled independently of the five rigid
poses and identical in both arms of each comparison.
"""
from pathlib import Path
from types import SimpleNamespace
import ast,os,sys,hashlib,json,time,typing,copy,itertools
import numpy as np
import transforms3d as t3d
from shapely.geometry import MultiPoint, Polygon
from sim_bottle80 import short_step


def read(p):return json.loads(p.read_bytes())


def extract(file,names,bindings=None):
    # Use the installed pure-Python methods without initializing graphics or PhysX.
    t=ast.parse(file.read_text())
    defs=[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(defs)==len(names), (file,names)
    into=dict(vars(typing),np=np,t3d=t3d,MultiPoint=MultiPoint,Polygon=Polygon,deepcopy=copy.deepcopy,
        combinations=itertools.combinations,TaskEnv=object,**(bindings or {}))
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(file),'exec'),into)
    return [into[n]for n in names]


def runtime(formal,native):
    root=Path(read(formal/'plan.json')['training_source'])
    sys.path.insert(0,str(root/'tools/dojo_grpo'))
    from bottle_geometry import reuse_bottom
    from bottle_reward_step import cached_reward_step
    global project,Manager,Task,baseline,prior
    baseline=reuse_bottom
    prior=cached_reward_step
    project,safe,check=extract(native/'utils/transformer.py',['calc_polygon','safe_deepcopy_keep_callable','check_1d'])
    parser,=extract(native/'env/reward_manager/func_parser.py',['Func_Parser'],dict(check_1d=check,calc_polygon=project))
    Manager,=extract(native/'env/reward_manager/reward_manager.py',['RewardManager'],dict(Func_Parser=parser,safe_deepcopy_keep_callable=safe))
    Task,=extract(native/'task/RoboDojo/tasks/put_bottles_into_dustbin.py',['PutBottlesIntoDustbinCommon'],dict(RewardManager=Manager))
    pools,=extract(root/'rlinf/envs/robodojo/protocol.py',['layout_pools'],dict(Path=Path,hashlib=hashlib,json=json,re=__import__('re')))
    cfg=read(formal/'native-g5.json')
    return pools(cfg['layout_root'],cfg['task'])


def samples(s,pools,native):
    assets=native/'Assets/Object/RoboDojo'
    cache={}
    for f in sorted(s.glob('accel6*/*/*/case/worker/observations.npz')):
        worker=f.parent
        if not (worker/'measurement.json').exists():continue
        rec=read(worker/'measurement.json')
        if rec['route'] not in ['DE','DG']:continue
        meta=read(worker/'reset-audit.json')
        mode=meta['mode']
        ids=meta['layout_ids']
        boxes=[]
        origin=[]
        with np.load(f)as data:
            if not {'0_poses','50_poses'} <= set(data.files):continue
            for k in ids:
                lay=read(Path(pools[mode][k]['scene_layout']))
                entries=[('Rigid',row)for row in lay['Rigid']['bottle']]+[('Geometry',lay['Geometry']['dustbin'][0])]
                assert [entry['label']for kind,entry in entries]==list(LABELS)
                items=[]
                origin.append([row['default_pos'] for kind,row in entries])
                for kind,row in entries:
                    key=(kind,row['category'],int(row['category_idx']))
                    if key not in cache:
                        record=read(assets/kind/key[1]/f'{key[2]:05d}'/'metadata.json')
                        cache[key]=np.asarray(record['geometry']['oriented_bbox']['vertices'],dtype=float)
                    assert np.allclose(row['scale'],1),row['scale']
                    items.append(cache[key])
                boxes.append(items)
            at=data['0_poses']
            xy=np.linalg.norm(at[:,:,:2]-np.asarray(origin)[:,:,:2],axis=-1)
            assert np.all(xy[:,:4]<.03), (f,float(xy[:,:4].max()),ids[0])
            for t in (0,50):
                poses=data[f'{t}_poses']
                assert poses.shape==(len(ids),5,7) and np.isfinite(poses).all()
                yield dict(x=poses,box=boxes,ids=ids,t=t,route=rec['route'],xy=float(xy[:,:4].max()))


LABELS=('bottle0','bottle1','bottle2','bottle3','dustbin')
class Layout:
    def __init__(self,data):
        self.x=data['x']
        self.box=data['box']
        self.calls=0

    def get_instance_name(self,env_idx,label):return LABELS.index(label)

    def get_instance_pose(self,inst_name,env_idx):
        self.calls+=1
        v=self.x[env_idx,inst_name]
        return v[:3],v[3:]

    def get_instance_bbox_vertices(self,inst_name,env_idx):return self.box[env_idx][inst_name]


def evaluate(data,mode,grip,states,observe):
    n=len(data['ids'])
    layout=Layout(data)
    m=Manager(n)
    parser=m.func_parser
    parser.layout_manager=layout
    parser._check_env_success=lambda j:True
    parser.all_robot_back_to_origin=lambda a:float(grip)
    parser.is_all_gripper_open=lambda a:float(grip)
    task=object.__new__(Task)
    task.reward_manager=m
    task.run_reward()
    task.get_score()
    assert len(m.score_list[0])==4
    box=layout.get_instance_bbox_vertices
    if mode!='original':
        parser.is_A_on_B_bottom=lambda q:baseline(parser,q,project,box)
    if mode=='cached':m.step=prior(m)
    if mode=='group':
        m.step=short_step(m,project,box,True,False)
    if mode=='shape' or mode=='audit':
        from sim_template80 import bind
        events=[]
        bind(m, 'reference' if mode=='audit' else 'shape',box,project,events)
    records=[]
    if observe:
        def calls(**kwargs):
            records.append(tuple(m.func_parser.is_A_on_B_bottom(dict(label_A=name,label_B='dustbin',
                env_idx=i,min_z_gap=0.,max_z_gap=.4)) for i in range(n)for name in LABELS[:4]))
        orig=m._evaluate_score_entries
        def verify(*args,**kwargs):
            if not records:calls()
            return orig(*args,**kwargs)
        m._evaluate_score_entries=verify
    elapsed=0.
    for j in states:
        m.score_completed_count[:]=[j]*n
        if j:m.check_list=[[]for i in range(n)];task.run_reward()
        start=time.perf_counter()
        m.step()
        elapsed+=time.perf_counter()-start
        records.append((tuple(m.score_completed_count),tuple(map(len,m.check_list))))
    if mode in ['shape','audit']:
        assert len(events)==len(states)
        assert [(c,a) for _,a,c in events]==records[-len(states):]
    return elapsed,layout.calls,records


def moving(s,pools,native):
    cache={}
    for f in sorted(s.glob('accel6*/*/*/case/worker/input600.npz')):
        worker=f.parent
        meta=read(worker/'reset-audit.json')
        for t in range(0,700,50):
            path=worker/f'input{t}.npz'
            if not path.is_file():continue
            xx=[];boxes=[];ids=[]
            counts=read(worker/'progress.json')['counts']
            with np.load(path)as data:
                for slot in range(4,8):
                    if t>=int(counts[slot]):continue
                    k=meta['layout_ids'][slot]
                    lay=read(Path(pools['eval'][k]['scene_layout']))
                    links=read(worker/f'layout{slot}'/'links.json')['links']
                    objs=data[f'physics{slot}']
                    names=[v.split('/')[-1]for v in links]
                    items=[];poses=[]
                    for kind,row in [('Rigid',el)for el in lay['Rigid']['bottle']]+[('Geometry',lay['Geometry']['dustbin'][0])]:
                        code=int(row['category_idx'])
                        cat=row['category']
                        tag=f'{cat}_{code}_'
                        choices=[i for i,name in enumerate(names)if name.startswith(tag)]
                        assert len(choices)==1,(worker,slot,tag,names[:5])
                        key=(kind,cat,code)
                        if key not in cache:
                            record=read(native/'Assets/Object/RoboDojo'/kind/cat/f'{code:05d}'/'metadata.json')
                            cache[key]=np.asarray(record['geometry']['oriented_bbox']['vertices'],dtype=float)
                        assert np.allclose(row['scale'],1)
                        items.append(cache[key])
                        poses.append(objs[choices[0],[0,1,2,6,3,4,5]])
                    yy=np.array(poses)
                    assert np.isfinite(yy).all() and np.allclose(np.linalg.norm(yy[:,3:],axis=-1),1,atol=.001)
                    ids.append(k)
                    boxes.append(items)
                    xx.append(yy)
            if xx:yield dict(x=np.array(xx),box=boxes,ids=ids,route='rollout',t=t,xy=0.)


def edge_cases(examples):
    """Probe XY bounds, floor, rim, arbitrary orientations, and both sides of contact."""
    r=np.random.default_rng(20261216)
    groups=[]
    for batch in range(32):
        ref=examples[batch%len(examples)]
        boxes=[];poses=[]
        for e in range(16):
            b=ref['box'][e%len(ref['box'])]
            q=r.normal(size=4);q/=np.linalg.norm(q)
            if batch%2==0:q=np.array([1.,0.,0.,0.])
            bin_v=b[4]@t3d.quaternions.quat2mat(q).T
            row=[]
            for j,box in enumerate(b[:4]):
                v=r.normal(size=4);v/=np.linalg.norm(v)
                a=box@t3d.quaternions.quat2mat(v).T
                axis=(batch+j)%3
                side=1 if j//2 else -1
                mid=(bin_v.mean(0)-a.mean(0))
                mid[axis]=side*((side*bin_v[:,axis]).max()-(side*a[:,axis]).max())+r.choice([0.,1e-12,-1e-12,1e-5,-1e-5,.01,-.01])
                row.append(np.r_[mid,v])
            row.append(np.r_[np.zeros(3),q])
            boxes.append(b)
            poses.append(row)
        groups.append(dict(box=boxes,x=np.array(poses),ids=list(range(16)),route='edge',t=0,xy=0.))
    return groups


def bench(d,s):
    from collections import Counter
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    native=Path(read(formal/'plan.json')['native_repo'])
    pools=runtime(formal,native)
    examples=list(samples(s,pools,native))+list(moving(s,pools,native))
    extra=edge_cases(examples)
    print('sources',len(examples),flush=True)
    assert examples
    counts=Counter()
    for data in examples:counts[data['route']]+=len(data['ids'])
    print(dict(counts),flush=True)
    out=dict(n=sum(counts.values()),rows=dict(counts),sources=len(examples),
             reset_xy_max_m=max(a['xy']for a in examples),scores={})
    correct=[]
    for mode in ['original','reference','cached','group','audit','shape']:
        trial=[evaluate(data,mode,True,[0,1,2,3],True)[-1]for data in examples+extra]
        if not correct:
            correct=trial
            out.update(categories={k:dict(inside=sum(sum(row[0])for data,row in zip(examples+extra,trial)if data['route']==k),bottles=sum(len(row[0])for data,row in zip(examples+extra,trial)if data['route']==k))for k in ('DE','DG','rollout','edge')})
        assert trial==correct,mode
        print(mode,'pass',flush=True)
    for mode in ['audit','cached','group','shape','shape','group','cached','audit']:
        info=[]
        for grip in [True,False]:
            rows=[evaluate(data,mode,grip,[0,1,2,3],False) for data in examples]
            info.append(dict(steps=out['n']*4,seconds=sum(x[0]for x in rows),pose_reads=sum(x[1]for x in rows),
                digest=hashlib.sha256(repr([x[2] for x in rows]).encode()).hexdigest()))
        out['scores'].setdefault(mode,[]).append(info)
        assert [x['digest']for x in info]==[x['digest']for x in out['scores']['audit'][0]]
        print(mode,[(round(t['seconds'],4),t['pose_reads'])for t in info],flush=True)
    (d/'results.json').write_text(json.dumps(out,indent=1))


if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir()
    bench(dest,dest.parents[1])
