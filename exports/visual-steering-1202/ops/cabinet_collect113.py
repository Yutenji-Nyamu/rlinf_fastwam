"""Collect the ten approved Drawer112 trajectories, replay on native cameras, publish two pools.

Run via the size policy Python: cabinet_collect113.py {prepare,capture,pack,run} --cards 5,6
prepare is CPU-only. capture spawns one isolated native SAPIEN process per selected GPU.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from size_runtime import AP, B, EVALUATION, environment, setting

OPS = Path(__file__).resolve().parent
SCRIPT = OPS / 'cabinet_collect113.py'
CP = B / 'size-ranking-1207/cabinet-priority'
ROOT = CP / 'iteration113'
BASE = CP / 'iteration75/prevent75/manifest.json'
BANK = B / 'public/cabinet-train-origin192-v1.json'
CAM = {'head':'observation.images.cam_high', 'left_wrist':'observation.images.cam_left_wrist',
       'right_wrist':'observation.images.cam_right_wrist'}
sys.path[:0] = [str(x) for x in (OPS/'gar', OPS, B/'training', B/'inference', B/'data')]


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def folder(s):
    return ROOT/(s['prompt']+'113')/f"seed-{s['seed']}"


def plan():
    data=read(OPS/'cases112-pools.json')
    cases=[s for p in ('prevent','reopen') for s in data[p]['collect']]
    assert len(cases)==len({s['seed'] for s in cases})==10
    assert 892 not in {s['seed'] for s in cases}
    return cases


def init_reference():
    import pyarrow.parquet as pq
    raw=Path(read(BASE)['raw'][0]['root'])
    col=pq.read_table(raw/'data/chunk-000/episode_000000.parquet',columns=['action'],use_threads=False).column(0)
    save(ROOT/'reference.json',col.to_pylist())


def prepare_one(s):
    """The CPU teacher is unchanged. Tap its first (physical) task, not its IK or forecast copies."""
    import numpy as np
    from cabinet_preview75 import api
    sim=api()
    from cabinet_teacher112 import trial112
    import vision107
    commands=[]
    states=[]
    records=[]
    def restore(k):
        ep=sim['restore'](k)
        if records:
            return ep
        records.append(ep)
        take=ep.task.take_action
        def record(cmd,*args,**kw):
            commands.append(cmd.copy())
            result=take(cmd,*args,**kw)
            st=ep.env._robot_state(ep.sub)
            states.append(vector(sim['points'](ep.task),st))
            return result
        ep.task.take_action=record
        return ep
    ref_x=read(BANK)['by_seed']['0']['initial_xyz'][1][0]
    cal=read(Path(vision107.__file__).with_suffix('.json'))['calibration']
    item=(s['seed'],s['trace'],s['entry'],'left' if s['prompt']=='prevent' else 'right')
    row=trial112(dict(sim,restore=restore),item,None,read(ROOT/'reference.json'),ref_x,cal)
    assert row['matched'] and row['native'] and row['stable'] and row['max_act_state_error']==0, row
    assert row['total']==len(commands)==s['end'] and row['cut_sha256']==s['action_sha256'],row
    assert row['spans112']==[{k:s[k] for k in ('prompt','entry','start','stop')}]
    root=folder(s)
    np.savez(root/'tape.npz',commands=commands,states=states)
    save(root/'tape.json',dict(spec=s,teacher=row,digest=hashlib.sha256((root/'tape.npz').read_bytes()).hexdigest()))


def vector(xyz,st):
    import numpy as np
    return np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                 st['left_gripper'],st['right_gripper'],st['qpos_target14']]


def verified(root,s):
    t=read(root/'tape.json')
    assert t['spec']==s and hashlib.sha256((root/'tape.npz').read_bytes()).hexdigest()==t['digest']
    return t


def cpu_env():
    cfg={**os.environ,**read(B/'inference-environment.json')}
    cfg.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_ICD_FILENAMES='/dev/null',
               VK_DRIVER_FILES='/dev/null',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               RPENT_LAZY_CUROBO='1',SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',
               RAYON_NUM_THREADS='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=os.pathsep.join(map(str,(B/'rpent',OPS,OPS/'gar',B/'inference',B/'training',B/'data'))))
    for name in ('LD_PRELOAD','RLINF_OPENDW_GPU_SCOPE_MANIFEST'):
        cfg.pop(name,None)
    return cfg


def worker(s,card=None):
    root=folder(s)
    root.mkdir(exist_ok=True,parents=True)
    name='tape' if card is None else 'chosen'
    receipt=root/(name+'.json')
    if card is not None:
        verified(root,s)
    if receipt.is_file():
        if card is None:
            verified(root,s)
        else:
            assert read(root/read(receipt)['directory']/'success.json')['spec']==s
        print('reuse',receipt,flush=True)
        return
    env=cpu_env() if card is None else environment(card)
    if card is not None:
        scope=read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
        assert int(env['CUDA_VISIBLE_DEVICES'])==scope['physical_gpu']==card
        env['PYTHONPATH']+=os.pathsep+str(OPS)
    begin=time.monotonic()
    print('start',name,s['seed'],card,flush=True)
    log=root/(name+'.log')
    with log.open('ab') as f:
        p=subprocess.run([AP,'-Bu',str(SCRIPT),name,'--seed',str(s['seed'])],cwd=B/'rpent',
                         env=env,stdout=f,stderr=subprocess.STDOUT)
    if card is not None and p.returncode==-11 and receipt.is_file():
        # An isolated worker can fault when dropping scene handles after both
        # atomic receipts have closed. Pack still validates every image and action.
        trial=root/read(receipt)['directory']
        ok=read(trial/'success.json')
        assert ok['spec']==s and ok['tape_sha256']==verified(root,s)['digest']
        assert ok['action_sha256']==s['action_sha256'] and all(ok['stable']) and ok['native_success']
        assert len(list((trial/'native_steps').glob('*/*.npz')))==s['end']
        print('late exit after verified capture',s['seed'],p.returncode,flush=True)
    elif p.returncode or not receipt.is_file():
        raise RuntimeError(f"{log} status {p.returncode} "+log.read_bytes()[-1800:].decode(errors='replace'))
    print('done',name,s['seed'],card,round(time.monotonic()-begin,2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','capture','pack','run','tape','chosen'))
    parser.add_argument('--phase',choices=('prevent','reopen'))
    parser.add_argument('--cards',default='5,6')
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Requires checks enabled')
    cases=[s for s in plan() if (not args.phase or args.phase==s['prompt']) and
           (args.seed is None or s['seed']==args.seed)]
    assert cases
    if args.mode in ('tape','chosen'):
        import traceback
        try:
            s,=cases
            (prepare_one if args.mode=='tape' else capture_one)(s)
        except Exception:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    if args.mode in ('run','prepare'):
        subprocess.run([setting('--pi05-python'),'-Bu','-c',
                       'from cabinet_collect113 import init_reference; init_reference()'],
                       env=cpu_env(),cwd=B/'rpent',check=True)
        with ThreadPoolExecutor(max_workers=min(4,len(cases))) as pool:
            list(pool.map(worker,cases))
    if args.mode in ('run','capture'):
        cards=list(map(int,args.cards.split(',')))
        assert len(cards)==len(set(cards)) and set(cards)<={5,6}
        def collect(j):
            for s in cases[j::len(cards)]:
                worker(s,cards[j])
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            list(pool.map(collect,range(len(cards))))
    if args.mode in ('run','pack'):
        if args.seed is not None:
            raise ValueError('Pack requires the whole selected phase')
        for phase in dict.fromkeys(s['prompt'] for s in cases):
            subprocess.run([setting('--pi05-python'),'-Bu','-c',
                            'import sys; from cabinet_collect113 import pack; pack(sys.argv[1])',phase],
                           env=cpu_env(),cwd=B/'rpent',check=True)


def capture_one(s):
    """Replay full precision commands. Only the rendered post-action targets are packed as teacher labels."""
    import numpy as np
    from cabinet_slots import touched
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before,record_step
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    enable()
    seed=s['seed']
    root=folder(s)
    teacher=verified(root,s)
    out=root/f'trial-{time.time_ns()}'
    out.mkdir()
    save(out/'options.json',s)
    with np.load(root/'tape.npz') as f:
        commands=f['commands']
        expected=f['states']
    bank=read(BANK)
    entry=bank['by_seed'][str(seed)]
    src=EVALUATION/s['trace']/'formal/A'/f'seed-{seed}'
    initial=read(src/'initial.json')
    assert entry['text']==initial['goal'] and entry['episode_info']['{a}']=='left'
    anchors={json.loads(x)['start'] for x in (src/'chunks.jsonl').read_bytes().splitlines()}
    task_name='put_object_cabinet'
    with setup_context(bank,seed,True):
        env=make_env(task_name,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0)
    task=sub.task
    try:
        assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
        assert np.abs(points(task)-initial['xyz']).max()<1e-5
        env.set_task_language(entry['text'])
        cam=_camera_meta(env._get_camera(sub,'head'))
        contacts=touched(task,[task.object,task.cabinet])
        flags=dict(task_name=task_name,task_config='demo_clean',seed=seed,stage=s['prompt'],
                   instruction=entry['text'],original_instruction=entry['text'],
                   arm='left' if s['prompt']=='prevent' else 'right')
        err=0.
        input_mae=[]
        actions=[]
        for i,cmd in enumerate(commands):
            assert i==task.take_action_cnt and not task.eval_success
            prefix=i<s['entry']
            obs=capture_before(env,sub,cam)
            if prefix and i in anchors:
                with np.load(src/f'input-{i:04d}.npz') as ref:
                    for k,v in zip(CAM,(ref['head'],*ref['wrists'])):
                        input_mae.append(float(np.mean(np.abs(obs[k].astype('f')-v))))
            task.take_action(cmd.copy(),action_type='qpos')
            after=env._robot_state(sub)
            delta=float(np.max(abs(vector(points(task),after)-expected[i])))
            assert delta<1e-5,(seed,i,delta)
            err=max(err,delta)
            label=cmd if prefix else after['qpos_target14']
            actions.append(np.asarray(label,np.float32).copy())
            record_step(out/'native_steps',dict(flags,phase='prefix_replay' if prefix else 'teacher'),
                        i,obs,label,after,env._episode_status(sub))
        assert task.eval_success and task.take_action_cnt==s['end']
        digest=hashlib.sha256(np.stack(actions[s['start']:s['stop']]).tobytes()).hexdigest()
        assert digest==s['action_sha256']
        held=[]
        for t in range(1,201):
            task.robot.set_gripper(1.,'left')
            task.scene.step()
            if t in (50,100,200):
                held.append(bool(task.check_success() and contacts()[0,0]==0))
        assert all(held)
        receipt=dict(spec=s,seed=seed,object=entry['episode_info']['{A}'],goal=entry['text'],
                     native_success=True,handoff=s['entry'],spans=[[s['start'],s['stop']]],
                     prefix=s['entry'],stop=len(actions),cohort=bank['sha256'],max_state_error=err,
                     action_sha256=digest,input_max_mae=max(input_mae),stable=held,
                     events=teacher['teacher']['events112'],tape_sha256=teacher['digest'])
    finally:
        env.offload(clear_cache=True)
    save(out/'success.json',receipt)
    save(root/'chosen.json',dict(directory=out.name))
    # Exit in this single-episode worker before Python releases native handles.
    # Both receipts are closed and offload already ran.
    os._exit(0)


def convert(args):
    """LeRobot 2.1 (same as cabinet_regrasp_pack). Keep the real episode outside its loss span."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from build_visual_pair import ImageStats, encoded_png, numeric_stats
    from cabinet_pools112 import verify_episode
    s,episode,offset,raw,out=args
    root=folder(s)
    src=root/read(root/'chosen.json')['directory']
    success=read(src/'success.json')
    assert success['spec']==s and all(success['stable'])
    assert success['tape_sha256']==verified(root,s)['digest']
    n=s['end']
    files=src/'native_steps'
    meta=[json.loads(line) for phase in ('prefix_replay','teacher')
          for line in (files/phase/'steps.jsonl').read_bytes().splitlines()]
    assert len(meta)==n and meta[-1]['episode_status']['eval_success']
    schema=pq.read_schema(raw/'data/chunk-000/episode_000000.parquet')
    data={k:[] for k in schema.names}
    image_stats={k:ImageStats() for k in CAM.values()}
    states=[]
    actions=[]
    prev=None
    for t,m in enumerate(meta):
        phase='prefix_replay' if t<s['entry'] else 'teacher'
        assert m['phase']==phase and m['seed']==s['seed'] and m['before_action_count']==t
        assert m['instruction']==success['goal'] and m['episode_status']['take_action_cnt']==t+1
        with np.load(files/phase/f'step-{t:06d}.npz') as f:
            state=f['qpos_target14']
            assert prev is None or np.array_equal(prev,state)
            prev=f['after_qpos_target14']
            label=f['action14']
            if phase=='teacher':
                assert np.array_equal(prev,label)
            states.append(state)
            actions.append(label)
            for camera,col in CAM.items():
                rgb=f[camera]
                assert rgb.shape==(240,320,3) and rgb.dtype==np.uint8 and rgb.max()>rgb.min()
                image_stats[col].add(rgb)
                data[col].append(encoded_png(rgb))
    verify_episode(s,actions,success)
    data.update({'observation.state':np.asarray(states,np.float32),'action':np.asarray(actions,np.float32),
                 'timestamp':np.arange(n,dtype=np.float32)/50,'frame_index':np.arange(n),
                 'episode_index':np.full(n,episode),'task_index':np.full(n,episode),'index':np.arange(offset,offset+n)})
    stats={k:v.result() for k,v in image_stats.items()}
    for name,arr in data.items():
        if name not in stats:
            assert np.isfinite(arr).all()
            stats[name]={k:v if k=='count' else np.asarray(v).flatten().tolist() for k,v in numeric_stats(arr).items()}
            data[name]=arr.tolist()
    table=pa.Table.from_pydict(data,schema=schema)
    dest=out/f'data/chunk-000/episode_{episode:06d}.parquet'
    pq.write_table(table,dest)
    assert pq.read_table(dest,use_threads=False).equals(table)
    label=dict(success,source=s['trace'],command=success['goal'],success=True,
               trigger=[s['entry'],s['prompt']],router='Drawer112')
    save(out/f'annotations/episode_{episode:06d}.json',label)
    print('packed',s['scene'],episode,offset,n,label['spans'],flush=True)
    return label,dict(episode_index=episode,stats=stats)


def pack(phase):
    from concurrent.futures import ProcessPoolExecutor
    import shutil
    from build_visual_pair import read_jsonl,write_jsonl
    from size_pools import PoolWindows
    base=read(BASE)
    raw=Path(base['raw'][0]['root'])
    dest=ROOT/(phase+'113')
    target=dest/'recovery'
    pending=dest/'recovery.building'
    spec=read(OPS/'cases112-pools.json')[phase]
    if not target.exists():
        data_dir=pending/'data/chunk-000'
        data_dir.mkdir(parents=True,exist_ok=True)
        (pending/'annotations').mkdir(exist_ok=True)
        critical=base['critical']
        prior=base['recovery']
        if phase=='reopen':
            critical=[]
            prior=[]
            for i,r in enumerate(base['raw']):
                review=read(CP/f'review-v2/episode_{i:06d}.json')
                span=review['segments'][1]
                assert span['phase']=='open' and span['start']<review['handle']<span['stop']
                critical.append(dict(r,spans=[[span['start'],span['stop']]]))
        pools=dict(raw=base['raw'],critical=critical,recovery=[])
        assert len(prior)==spec['previous']
        rows=[]
        total=0
        if prior:
            # Old Parquet frame indices and annotations stay valid by preserving their order.
            old=Path(prior[0]['root'])
            stats=read_jsonl(old/'meta/episodes_stats.jsonl')
            for i,r in enumerate(prior):
                assert Path(r['root'])==old and total==r['offset']
                ann=Path(f'annotations/episode_{i:06d}.json')
                label=read(old/ann)
                assert label['spans']==r['spans'] and label['success'] and label['seed']!=892
                assert stats[i]['episode_index']==i
                for name in (ann,Path(f'data/chunk-000/episode_{i:06d}.parquet')):
                    shutil.copyfile(old/name,pending/name)
                rows.append((label,stats[i]))
                pools['recovery'].append(dict(r,root=str(target)))
                total+=label['stop']
        jobs=[]
        for s in spec['collect']:
            assert s['seed']!=892 and s['prompt']==phase
            jobs.append((s,len(prior)+len(jobs),total,raw,pending))
            pools['recovery'].append(dict(scene=s['scene'],root=str(target),spans=[[s['start'],s['stop']]],offset=total))
            total+=s['end']
        with ProcessPoolExecutor(max_workers=min(len(jobs),4)) as workers:
            rows.extend(workers.map(convert,jobs))
        info=read(raw/'meta/info.json')
        assert info['fps']==50
        info.update(total_episodes=len(rows),total_frames=total,total_tasks=len(rows),splits={'train':f'0:{len(rows)}'})
        for col in CAM.values():
            info['features'][col]['shape']=[3,240,320]
        meta=pending/'meta'
        save(meta/'info.json',info)
        write_jsonl(meta/'episodes.jsonl',[dict(episode_index=i,tasks=[r['command']],length=r['stop']) for i,(r,_) in enumerate(rows)])
        write_jsonl(meta/'tasks.jsonl',[dict(task_index=i,task=r['command']) for i,(r,_) in enumerate(rows)])
        write_jsonl(meta/'episodes_stats.jsonl',[st for _,st in rows])
        counts={k:sum(b-a for r in group for a,b in r['spans']) for k,group in pools.items()}
        assert counts==spec['counts']
        for start in (0,500,24997):
            stream=PoolWindows(pools,{},1000,start,start+3)
            hits=[]
            for i in range(len(stream)):
                k,r,t,w=stream.locate(i)
                assert any(a<=t and t+w<=b for a,b in r['spans']) and 1<=w<=50
                hits.append(k)
            assert [hits.count(k) for k in pools]==[16,32,48] and set(hits[1::2])=={'recovery'}
        seeds=[r['seed'] for r,st in rows]
        summary=dict(attempted=[s['seed'] for s in spec['collect']],passed=[s['seed'] for s in spec['collect']],
                     rejected=[],all_seeds=seeds,held_out=892,counts=counts,episodes=len(rows),frames=total,
                     new_frames=sum(s['end'] for s in spec['collect']),draws_per_3_updates=[16,32,48])
        save(meta/'complete113.json',dict(spec=spec,manifest=pools,summary=summary))
        pending.rename(target)
    done=read(target/'meta/complete113.json')
    assert done['spec']==spec
    for name,field in (('collection','summary'),('manifest','manifest')):
        path=dest/(name+'.json')
        if path.exists():
            assert read(path)==done[field]
        else:
            save(path,done[field])
    print(phase,done['summary'],flush=True)


if __name__=='__main__':
    main()
