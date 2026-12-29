"""X186 CPU scheduling rehearsal, no rollout or policy execution. Run from X186."""
from contextlib import ExitStack,redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,io,json,os,subprocess,sys


def main(source=None):
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import job186  # Match the training driver's module search order.
    import eval185 as ev
    import evalrecipe186 as recipe
    w=ev.w
    dig=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    files={}
    assert hasattr(hashlib,'file_digest')
    for name in recipe.FILES:
        tpl=ev.X.parent/'x185b128'/name
        assert recipe.build(name,tpl.read_text())==(ev.X/name).read_text()
        files[name]=dig(ev.X/name)
    native=ev.M/'native186/native48.json'
    reference=ev.read(native)['tasks']
    bank=[ev.mid.bank(t) for t in range(5)]
    records=[]
    for t,item in enumerate(reference):
        seeds=[z[0] for z in item['cases']]
        assert len(set(seeds))==len(seeds)==48
        assert ev.mid.PANEL[t]['seeds']==seeds
        assert item['bank_sha256']==bank[t]['sha256']
        assert item['task']==w.TASKS[t]
        actual=ev.read(ev.H/'native186/scores'/str(t)/'native.json')
        assert {z['seed'] for z in actual['cases']}==set(seeds)
        assert len(actual['cases'])==48
        for seed,_,_,_,_,noise in item['cases']:
            expected=int.from_bytes(hashlib.sha256(f"{item['task']}:{seed}:1".encode()).digest()[:8],"big")%(2**63-1)
            assert str(expected)==str(noise)
        records.append(dict(task=w.TASKS[t],seeds=seeds))
    # Follow uses its real iterator, RGB frames, trajectories, FK and mask codec.
    code=Path(__file__).read_text(encoding='utf-8') if source is None else source
    env=ev.model_env('')
    env.update(VK_ICD_FILENAMES='/dev/null',VK_DRIVER_FILES='/dev/null')
    proc=subprocess.run([ev.XPY,'-Bu','-','--follow'],cwd=ev.X,input=code,text=True,
                        env=env,stdout=subprocess.PIPE,check=True)
    follow=json.loads(proc.stdout.strip().splitlines()[-1])
    assert sum(follow['groups'])==778 and sum(follow['outputs'])==3215
    claimed=set()
    waves=[]
    def wave(folder,services,t,jobs,lanes,routes):
        # Replace only rollout workers. All receipts are synthetic sentinels in a temp tree.
        assert [Path(d['out']).name for d in routes]==['reactive','autonomous']
        assert all(d['offset']==0 and d['revision']==revision for d in routes)
        assert folder.is_relative_to(root)
        reports=folder/f'clients-{t}-{len(waves)}'
        reports.mkdir()
        dummy=dict(gpu=[[5,100],[6,100]],free_host_GiB=100,elapsed=0,failures=[])
        (reports/'resources.jsonl').write_text(json.dumps(dummy)+'\n')
        ev.save(reports/'current.json',dummy)
        before=len(claimed)
        for seed,pairs in jobs:
            assert seed in records[t]['seeds']
            assert list(pairs)==[(0,5),(0,6),(0,7),(0,8),(1,5)]
            for route,ch in pairs:
                key=(t,seed,route,ch)
                assert key not in claimed
                claimed.add(key)
                where=Path(routes[route]['out'])/str(t)/str(ch)/str(seed)
                assert where.is_relative_to(root)
                where.mkdir(parents=True)
                (where/'tape.npz').write_bytes(b'cpu scheduling sentinel only')
                data=dict(channel=ch,task=w.TASKS[t],seed=seed,checkpoint=revision,scenes=bank[t]['sha256'],
                          errors=0,calls=[dict(end=1)],steps=1,limit=1,success=False,events=[],stable=False,
                          reset_s=0,wall=0,preview_s=0,execution_s=0,policy_s=0,pixels_s=0,space='ee',
                          reactive=(route==0),settle=200,text=bank[t]['by_seed'][str(seed)]['text'])
                ev.save(where/'result.json',data)
        waves.append(dict(t=t,new_seeds=len(jobs),new_cases=len(claimed)-before))
        return reports
    with TemporaryDirectory(prefix='x186-cpu-') as tmp, ExitStack() as patches:
        root=Path(tmp)
        revision='cpu-scheduler-rehearsal'
        (root/'follow').mkdir()
        ev.save(root/'follow/done.json',dict(groups=sum(follow['groups']),outputs=sum(follow['outputs']),
                                               revision=revision))
        patches.enter_context(patch.dict(os.environ,{'X185_SOCKET':str(root)}))
        patches.enter_context(patch.object(Path,'is_socket',lambda p:p in (root/'5',root/'6')))
        patches.enter_context(patch.object(ev,'parallel',lambda *a:None))
        patches.enter_context(patch.object(ev,'stage',lambda:None))
        patches.enter_context(patch.object(w,'end',lambda p:None))
        patches.enter_context(patch.object(w,'wave',wave))
        patches.enter_context(patch.object(w.base,'resources',lambda:dict(gpu=[[5,0],[6,0]])))
        patches.enter_context(patch.object(w,'launch',w.launch))
        patches.enter_context(patch.object(w,'note',w.note))
        with redirect_stdout(io.StringIO()):
            ev._evaluate(root/'not-a-checkpoint',root,revision)
        summary=ev.read(root/'done.json')
        saved=ev.read(root/'scores/panel48.json')['tasks']
        for t,item in enumerate(saved):
            assert item['seeds']==records[t]['seeds']
            assert len(item['scores'])==5 and all(i['n']==48 for i in item['scores'])
        assert len(claimed)==summary['rollouts']==1200
        assert [z['new_seeds'] for z in waves]==[4,12,24,8,48,48,48,48]
        # Exercise normal resumption without repeating a single pair.
        (root/'scores/done.json').unlink()
        with redirect_stdout(io.StringIO()):
            ev._evaluate(root/'not-a-checkpoint',root,revision)
        assert len(waves)==8
    print(json.dumps(dict(mode='CPU dry schedule only, real fixed panel and follow inputs',
                          recipe_sha256=dig(ev.X/'evalrecipe186.py'),generated_sha256=files,
                          native_sha256_strip=hashlib.sha256(native.read_bytes().strip()).hexdigest(),
                          panel=records,waves=waves,claims=len(claimed),duplicate=0,resume_extra_claims=0,
                          follow=follow),separators=(',',':')))


def follow_cases():
    from collections import Counter
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from evalfollow import cases,BASE,sparse
    import numpy as np
    from xdata import FK
    fk=FK(BASE/'kinematics.npz')
    groups=Counter()
    calls=Counter()
    names=set()
    seen=set()
    slots=[]
    for ref,j,arm,rgb,state,choices in cases('joint'):
        assert 0<=j<160 and rgb.shape==(3,240,320,3)
        assert arm.start in (0,7) and arm.stop==arm.start+6
        assert ref['name'] not in names
        names.add(ref['name'])
        task=int(ref['stage'].split('-',1)[0])
        groups[task]+=1
        calls[task]+=len(choices)+1
        slots.append(j+1)
        for key in ('free',*choices):
            tag=ref['name']+'-'+str(key)
            assert tag not in seen
            seen.add(tag)
            inp=[] if key=='free' else [dict(slot=j+1,offset=arm.start,values=choices[key][j,arm])]
            guide,mask=sparse(fk,inp)
            assert np.isfinite(guide).all() and mask.shape==guide.shape==(160,20)
            assert mask.sum()==(0 if key=='free' else 9)
            if inp:
                off=10*(arm.start//7)
                assert mask[j,off:off+9].all()
    assert len(names)==778 and len(seen)==3215
    print(json.dumps(dict(groups=[groups[t]for t in range(5)],outputs=[calls[t]for t in range(5)],
        min_slot=min(slots),max_slot=max(slots),names_sha256=hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest())))


if __name__=='__main__':
    if sys.argv[1:]==['--follow']:follow_cases()
    elif not sys.argv[1:]:main()
    else:raise ValueError(sys.argv[1:])
