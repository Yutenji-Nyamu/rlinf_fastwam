"""One resident actor receives the first three-view frame from every group. Fixed replay stays separate."""
from sim_bench61 import s,sys,Path,np,time
from sim_trial_twin import SRC,BANK
from size_policy_service import SizePolicy,batched_pi05
from hashlib import sha256

def probe(root):
    seeds=s.read(BANK)['seeds'][:4]
    init=s.read(SRC/f'seed-{seeds[0]}/initial.json')
    service=SizePolicy(Path(init['checkpoint']),Path(s.setting('--pi05-rlinf-repo')),0,8,0,root/'actor.jsonl')
    label=sys.argv[2] if len(sys.argv)>2 else 'TG128'
    assert label in ('TG64','TG128')
    remaining=set(range(int(label[2:])//8))
    stop=time.time()+1370
    rows=[]
    try:
        while remaining and time.time()<stop:
            for i in sorted(remaining):
                group=root/label/str(i)
                files=[group/'case'/f'view{j}-0.npy' for j in range(8)]
                if not all(p.is_file() for p in files):continue
                try:frames=np.stack([np.load(p) for p in files])
                except (ValueError,EOFError,OSError):continue
                seed=seeds[i%4]
                path=SRC/f'seed-{seed}'
                init=s.read(path/'initial.json')
                with np.load(path/'input-0000.npz')as data:state=data['state'][None]
                with np.load(group/'group.npz')as data:tape=dict(data)
                req=[dict(main_images=frames[j,:1],wrist_images=frames[j:j+1,1:],extra_view_images=None,states=state,
                       task_descriptions=[init['goal']],**{batched_pi05.REQUEST_KEY:dict(seed=seed,call=0,noise_seed=int(n))})
                       for j,n in enumerate(tape['noise'])]
                t=time.monotonic()
                acts=np.stack([r['action'] for r in service._predict_group(req)])
                err=np.degrees((acts-tape['actions'])[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
                rows.append(dict(group=i,seed=seed,seconds=time.monotonic()-t,rms=float(np.mean(err**2)**.5),
                                 rgb=sha256(frames.tobytes()).hexdigest(),act=sha256(acts.tobytes()).hexdigest()))
                remaining.remove(i)
                s.save(root/('policy.json' if label=='TG128' else 'policy64.json'),rows)
            if remaining:time.sleep(.4)
        assert not remaining
        ctrl=root/label
        refs=sorted(rows,key=lambda x:x['group'])
        (ctrl/'actor_ready').touch()
        repeat=[]
        until=time.time()+860
        for j in (2,3):
            while not (ctrl/f'b{j}-go').exists():
                if (ctrl/'abort').exists() or time.time()>until:return
                time.sleep(.05)
            for b in range([16,12][j-2]):
                if (ctrl/f'b{j}-end').exists():break
                t=time.time()
                res=np.stack([r['action'] for r in service._predict_group(req)])
                repeat.append(dict(phase=j,elapsed=time.time()-t,at=t,same=bool(np.array_equal(res,acts))))
                s.save(root/'during.json',repeat)
    finally:service.batches.close()
if __name__=='__main__':probe(Path(sys.argv[1]))
