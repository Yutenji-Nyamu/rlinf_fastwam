"""Repeat Isaac resets in process. Pair schedule order and record physical drift before evaluating policy input."""
import concurrent.futures as cf
import os,sys,json,shutil,time,traceback
from pathlib import Path
from sim_width65 import HERE,s

# The native launcher's Python entry is private to this benchmark directory.
def instrument(folder):
    path=folder/'sim_trial_dojo.py'
    code=path.read_text()
    def insert(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)
    insert('    if change == "physics":','''    if change == "dense_tail":
        source=source.replace(draw, "        if (idx < 150 and idx % 20 == 0) or (idx >= 150 and idx % 5 == 0):\\n")
    elif change == "physics":''')
    insert('    trace = {"actions": actions}', '''    lane=int(loop.output.parents[1].name)
    round67=loop.trial_round67
    ref_lane=(lane in (0,1,6)) if mode=='eval' else (lane in (2,3))
    change67='ref'
    if not ref_lane and ((lane in (4,5)) != bool(round67)):
        change67='dense_tail' if mode=='eval' else 'short_static'
        warmup(loop.env,change67)
    trace = {"actions": actions}''')
    insert('    settings = carb.settings.get_settings()', '''    points=[]
    tick=0
    probe_time=0.
    def checkpoint(label):
        nonlocal probe_time
        if mode!='eval' or ids[0]!=0:return
        b=time.monotonic()
        try:
            lm=loop.env.scene_manager.layout_manager
            xyz,rot=lm.get_instance_pose(env_idx=6,label='bottle3')
            points.append([tick,label,np.r_[np.array(xyz).reshape(-1),np.array(rot).reshape(-1)].astype(float).tolist()])
        except Exception as exc:
            if not points:points.append([tick,label,str(type(exc).__name__)])
        probe_time+=time.monotonic()-b
    settings = carb.settings.get_settings()''')
    insert('    sizes = []','''    info.update(condition=change67,round=round67)
    sizes = []
    originals=[]''')
    insert('        original = getattr(obj, name)','''        original = getattr(obj, name)
        originals.append((obj,name,original))''')
    insert('            rec["calls"] += 1','''            nonlocal tick
            rec["calls"] += 1
            if label=='sim_step':
                site=sys._getframe(1)
                ck=site.f_code.co_name
                if tick==0 or tick%200==0:checkpoint('before:'+ck)
                tick+=1''')
    insert('                rec["seconds"] += elapsed','''                rec["seconds"] += elapsed
                if label=='sim_step' and (tick<=800 or tick%5==0):
                    checkpoint(ck)
                if label=='apply':checkpoint('after_layout')
                if label=='check':checkpoint('after_stability')''')
    insert('    started = time.monotonic()', '''    metric(loop.env.scene_manager,"apply_saved_poses","apply")
    metric(loop.env.scene_manager.layout_manager,"check_layout_stability","check")
    started = time.monotonic()''')
    insert('    np.savez(target/"observations.npz", **trace)', '''    for obj,k,orig in originals:setattr(obj,k,orig)
    info["probe_seconds"]=probe_time
    (target/f"pose{round67}.json").write_text(json.dumps(points))
    suffix="" if not round67 else "-repeat"
    np.savez(target/("observations"+suffix+".npz"), **trace)''')
    insert('(target/"measurement.json").write_text','(target/("measurement"+suffix+".json")).write_text')
    insert('            return record(loop)','''            initial=loop.env.setup_scene
            # The full-width template always starts a fresh process per wave.
            rounds=2 if loop.output.parents[2].name in ('oneDE','oneDG') else 1
            for r in range(rounds):
                loop.trial_round67=r
                loop.env.setup_scene=initial
                record(loop)
            return False''')
    compile(code,str(path),'exec')
    path.write_text(code)

def one(root,key,i):
    rank=i%(2 if key=='DE' else 4)
    box=root/key/str(i)
    case=box/'case'
    case.mkdir(parents=True)
    deck=root.parent/'accel59/width'/key/str(rank)
    shutil.copyfile(deck/'tape.npz',box/'tape.npz')
    origin=root.parent/'accel60'/key/'repeat'/str(rank)
    cache=(origin/'cache').resolve()
    if key=='DE' and i>=2:cache=(root.parent/'accel66/DE56'/str(i)/'cache').resolve()
    if key=='DG' and i>=4:cache=(root.parent/'accel59/width/DG'/str(i-4)/'cache').resolve()
    assert (cache/'kit').is_dir(),cache
    (box/'cache').symlink_to(cache)
    begin=time.time()
    try:
        s.dojo(case,key,'ref',s.CASES[key][0],shard=rank)
        m=s.read(case/'worker/measurement.json')
        row=dict(seconds=time.time()-begin,phases=[m['condition']],times=[[m['reset_s'],m['step_s']]])
        s.save(box/'stats.json',row)
        print(time.ctime(),key,i,row,flush=True)
    except Exception:traceback.print_exc()

def local_diagnostics(bound):
    def launch(cmd,env,cwd,log,seconds,card):
        if log.name=='native.log':
            cmd=list(cmd)
            cmd[cmd.index('--kit_args')+1]+=' --/crashreporter/enabled=false'
        return bound(cmd,env,cwd,log,seconds,card)
    return launch

def run(root):
    instrument(HERE)
    previous=s.bound
    s.bound=local_diagnostics(previous)
    try:
        with cf.ThreadPoolExecutor(13)as pool:
            tasks=[pool.submit(one,root,key,i)for key,n in [('DE',7),('DG',6)] for i in range(n)]
            for task in tasks:task.result()
    finally:
        s.bound=previous
