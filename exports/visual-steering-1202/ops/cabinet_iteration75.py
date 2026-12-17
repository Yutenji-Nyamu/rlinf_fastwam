"""Front of the drawer queue. Three independent guide changes, one frozen task.
Only the earlier authorized 5,6 pair is used, after the 15-arm sweep releases it.
"""
import json,os,sys,time,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cabinet_stages as cs
import size_experiment_queue as q
from cabinet_experiment import read,save,BANK
from size_runtime import AP,environment
import cabinet_sweep73 as panel

ROOT=cs.ROOT/'iteration75'
CONTROL=cs.ROOT/'controlled-73'
REF='fixed73-recenter-44500'
PREV='recenter-best'
STEPS={'placement75':25000,'retry75':25000,'prevent75':30000}
ORDER=list(STEPS)

def options(phase,seed):
    arm=REF
    if phase=='placement75':
        gate=read(CONTROL/f'audit75/{seed}.json')
        ev=gate['events'][-1]
        pf=read(CONTROL/f'pf75/{seed}.json')
        assert pf['native'] and pf['entry']<1e-5 and pf['bits']==3
        assert gate['switched'] and not gate['original'] and gate['prefix']<1e-5
        kind=ev['kind']
        yield dict(arm=arm,prefix=ev['step'],kind=kind,
                   rate=1. if kind=='carry' else (.10 if ev.get('boundary')else .06),delay=5 if kind=='carry' else 0)
        return
    if phase=='prevent75':
        if seed in [61,70]:arm=PREV
        if seed==1008:arm='recenter-final'
        forecast=read(CONTROL/f'fall75/{arm}-{seed}.json')
        assert forecast['cut'] and forecast['fallen']
        spec=dict(arm=arm,prefix=forecast['cut'],forecast=forecast,retreat=.10)
    else:
        if seed in [658,1242]:arm=PREV
        spec=dict(arm=arm,prefix=100 if seed in [70,964] else 250,retreat=.08)
    old=cs.ROOT/'regrasp-v1'/f'seed-{seed}'
    if (old/'chosen.json').exists():
        yield dict(read(old/read(old/'chosen.json')['directory']/'options.json'),**spec)
    for opt in [dict(top=True,carry=True),dict(carry=True,lane=True,align=True,front=-.018,hover=.125),
                dict(top=True,carry=True,lane=True,front=-.015,home=True),dict(top=True,tilt=.91,clear=True,lift=.127,front=-.015)]:
        yield dict(opt,**spec)

def targets():
    return dict(placement75=[563,1008,1176,1842,223,1097,1954],
                retry75=[70,940,964,658,1242],prevent75=[281,819,877,61,70,1008])

def capture(phase,seed,card):
    case=ROOT/phase/f'seed-{seed}'
    receipt=case/'chosen.json'
    if receipt.is_file():return
    for index,opts in enumerate(options(phase,seed)):
        folder=case/f'trial-{index}'
        opts=dict(opts,seed=seed,iteration=phase)
        if (folder/'options.json').exists():assert read(folder/'options.json')==opts
        if (folder/'failed.json').exists():continue
        save(folder/'options.json',opts)
        if not (folder/'success.json').exists():
            if (folder/'native_steps').exists():
                # Resume a partially recorded episode without appending duplicate step numbers.
                folder=folder.with_name(folder.name+'-retry-'+str(time.time_ns()))
                save(folder/'options.json',opts)
            env=environment(card)
            env['PYTHONPATH']+=os.pathsep+str(q.OPS)
            with (folder/'run.log').open('ab') as f:
                status=subprocess.run([AP,'-Bu',str(q.OPS/'cabinet_teacher75.py'),str(folder)],
                      cwd=q.B/'rpent',env=env,stdout=f,stderr=subprocess.STDOUT)
            if not (folder/'success.json').exists():
                msg=(folder/'run.log').read_text(errors='replace')[-600:]
                if not any(x in msg for x in ('StageFailure','No path','Empty grip','No verified lift','No native placement','No stable top face')):
                    raise RuntimeError((phase,seed,status.returncode,msg))
                save(folder/'failed.json',dict(status=status.returncode,reason=msg))
                continue
        rec=read(folder/'success.json')
        assert rec['native_success'] and rec['seed']==seed and rec['max_state_error']<1e-5
        if phase!='placement75':
            phases={row["stage"]:row for row in rec["stages"]}
            grasp,lift=phases["regrasp"],phases["lift"]
            if rec["stop"]>700 or grasp["bits"]!=3 or lift["bits"]!=3 or lift["xyz"][0][2]-grasp["xyz"][0][2]<.12:
                save(folder/'failed.json',dict(reason='Not a valid bilateral lift within the action budget'))
                continue
        save(receipt,dict(directory=folder.name,seed=seed,cut=rec['prefix'],stop=rec['stop']))
        return

def prepare(phase):
    dst=ROOT/phase
    if (dst/'manifest.json').is_file():return
    cases=targets()[phase]
    def worker(card,group):
        for seed in group:capture(phase,seed,card)
    q.status('cabinet_capture75',phase=phase,cards=list(q.CARDS),cases=cases,directory=str(dst))
    with ThreadPoolExecutor(2)as pool:
        tasks=[pool.submit(worker,card,cases[j::2]) for j,card in enumerate(q.CARDS)]
        for t in tasks:t.result()
    chosen=[];missing=[]
    for seed in cases:
        p=dst/f'seed-{seed}'
        if (p/'chosen.json').exists():chosen.append(p/read(p/'chosen.json')['directory'])
        else:missing.append(seed)
    save(dst/'collection.json',dict(attempted=cases,rejected=missing,passed=[read(f/'success.json')['seed']for f in chosen]))
    if not chosen:return
    if phase=='placement75':
        import cabinet_recenter_pack as pack
    else:
        import cabinet_regrasp_pack as pack
    prior=[] if phase=='prevent75' else [k for k in pack.CANDIDATES if (pack.WORK/f'seed-{k}/chosen.json').is_file()]
    assert len(prior)==dict(placement75=4,retry75=8,prevent75=0)[phase]
    pack.pack(prior,dst/'recovery',extra=chosen,prefix=phase)

def test(phase,role,path,*,report_root=ROOT,joint=None):
    table=read(cs.FAST/'regrasp50k-best/size_slots.json')
    name=dict(placement75='recenter',retry75='regrasp',prevent75='prevent')[phase]
    table['tables'][name]=dict(checkpoint=str(path),table='guide')
    if phase!='retry75':table['scheduler']='cabinet-'+phase
    tag=f"cabinet-{phase}-{role}-{path.name.removeprefix('global_step_')}"
    if joint is not None:
        assert set(joint)==set(STEPS)
        table['scheduler']='cabinet-joint93'
        for key,p in (('regrasp','retry75'),('prevent','prevent75'),('recenter','placement75')):
            table['tables'][key]=dict(checkpoint=str(joint[p]),table='guide')
        tag='cabinet-joint93-'+role+'-'+'-'.join(joint[p].name[12:] for p in STEPS)
    wt=cs.FAST/tag
    spec=wt/'size_slots.json'
    if spec.exists():assert read(spec)==table
    save(spec,table)
    label=tag+q.CABINET_PROTOCOL
    stats=q.evaluate(label,wt,'A','formal')
    cohort=read(BANK)
    assert stats['n']==192 and stats['language_protocol']==cohort['sha256']
    folder=q.EVALUATION/label/'formal/A'
    wins=set();used=set()
    actual=set()
    for log in folder.glob('batches-g*.jsonl'):
        for line in log.read_bytes().splitlines():
            for t in json.loads(line)['requests']:
                assert t['numerical_width']==16
                actual.add((t['seed'],t['noise_seed'],tuple(t['prompt_route'])))
    for seed in cohort['seeds']:
        case=folder/f'seed-{seed}'
        if read(case/'result.json')['native_success']:wins.add(seed)
        for j,chunk in enumerate(map(json.loads,(case/'chunks.jsonl').read_bytes().splitlines()),1):
            expected=int.from_bytes(hashlib.sha256(f"put_object_cabinet:{seed}:{j}".encode()).digest()[:8],'big')%(2**63-1)
            assert chunk['instruction']==cohort['by_seed'][str(seed)]['text'] and chunk['noise_seed']==expected
            assert (seed,expected,tuple(chunk['route'])) in actual
            if name in chunk['route']:used.add(seed)
    ref=set(read(CONTROL/'regrasp-46500.json')['wins'])
    assert len(wins)==stats['success']
    sources={read(p)['seed']for p in (ROOT/phase/'recovery/annotations').glob('*.json')}
    report=dict(step=path.name,success=len(wins),triggered=sorted(used),triggered_wins=sorted(used&wins),
                gained=sorted(wins-ref),lost=sorted(ref-wins),outside_sources=[len(wins-sources),192-len(sources)],
                unmatched=sorted((wins^ref)-used)if phase!='retry75'else None)
    if joint is not None:
        report=dict(success=len(wins),failed=sorted(set(cohort['seeds'])-wins),tag=tag,
                    steps={k:v.name for k,v in joint.items()},scheduler=table['scheduler'])
    save(report_root/('joint' if joint is not None else phase)/f'{role}.json',report)
    return report

def check():
    import torch
    from size_prompts import _read
    assert tuple(q.CARDS)==(5,6)
    assert len(read(CONTROL/'request.json')['rows'])==15
    parent=Path(read(cs.ROOT/'slot1-selected.json')['parents']['task'])
    frozen=_read(parent/'size_prompt.pt')
    for guide,n in [('recenter',44500),('regrasp',46500)]:
        state=_read(cs.FAST/f'slot2-{guide}-256-adamw/checkpoints/global_step_{n}/size_prompt.pt')
        assert state['order']==['guide','task'] and all(torch.equal(state['task'][k],frozen['task'][k])for k in ('vision','action'))
    for card in q.CARDS:
        env=environment(card)
        assert int(env['CUDA_VISIBLE_DEVICES'])==read(Path(env["RLINF_OPENDW_GPU_SCOPE_MANIFEST"]))["physical_gpu"]==card
    for phase,seeds in targets().items():
        for seed in seeds:
            opt=next(options(phase,seed))
            p=panel.q.EVALUATION/f"cabinet-{opt['arm']}-cabinet-train-origin192-v1/formal/A/seed-{seed}"
            assert not read(p/'result.json')['native_success']
            print(phase,seed,opt.get('kind','grasp'),opt['prefix'])
    import cabinet_recenter_pack, cabinet_regrasp_pack
    return parent

def extend93(parent,request):
    dest=ROOT/'extend93'
    order=['prevent75','placement75','retry75']
    assert request==dict(order=order,decay=STEPS,target=40000,roles=list(cs.ORDER),scenes=192,width=16)
    cs.STEPS[2]=request['target']
    summary={}
    chosen={}
    for phase in order:
        weights=cs.train(2,phase,parent)
        assert len(set(weights.values()))==3
        chosen[phase]=weights
        summary[phase]={role:test(phase,role,weights[role],report_root=dest) for role in cs.ORDER}
        save(dest/'progress.json',summary)
    summary['joint']={}
    for role in cs.ORDER:
        joint={phase:chosen[phase][role]for phase in order}
        summary['joint'][role]=test('placement75',role,joint['placement75'],report_root=dest,joint=joint)
        save(dest/'progress.json',summary)
    save(dest/'complete.json',summary)
    save(ROOT/'complete.json',summary)


def run():
    parent=check()
    assert len(read(CONTROL/'complete.json'))==15
    assert read(ROOT/'request.json')['targets']==targets()
    q.start_service=panel.launch
    assert read(ROOT/'request.json')['steps']==STEPS
    for phase in ORDER:
        if not (ROOT/phase/'collection.json').exists() or not (ROOT/phase/'manifest.json').exists():
            prepare(phase)
    request=ROOT/'extend93/request.json'
    if request.exists():return extend93(parent,read(request))
    summary={}
    for phase in ORDER:
        if not (ROOT/phase/'manifest.json').exists():
            summary[phase]=dict(status='no accepted demonstrations')
            continue
        if phase=='placement75':
            old=cs.FAST/'slot2-recenter-256-adamw/checkpoints/global_step_44500'
            summary['route-only']=test(phase,'route-only',old)
        cs.STEPS[2]=STEPS[phase]
        weights=cs.train(2,phase,parent)
        summary[phase]={role:test(phase,role,weights[role]) for role in cs.ORDER}
        save(ROOT/'progress.json',summary)
    save(ROOT/'complete.json',summary)

if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='run':run()
