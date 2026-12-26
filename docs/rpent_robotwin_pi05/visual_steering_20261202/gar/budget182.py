"""Authoritative run lengths for the five-task experiment and the drawer comparison."""
JOINT=200_000
SINGLE=100_000
JOINT_PARTS=30
JOINT_PASSES=2

def length(mode):
    return {'joint':JOINT,'single':SINGLE,'smoke':12}[mode]

def position90(mode):
    return length(mode)*9//10

def saved(job,mode):
    """Match the compact dual-rank save contract up to this run's actual budget."""
    import json
    def read(p):return json.loads(p.read_bytes())
    receipt=job/'retention118.json'
    if not receipt.exists():return 0
    rec=read(receipt)
    k=rec['latest']
    if not (0<k<=length(mode) and k%500==0 and k in rec['full'] and str(k) in read(job/'checkpoint-loss-history.json')):
        raise ValueError('incomplete or out-of-budget training step')
    ck=job/'checkpoints'/f'global_step_{k}'
    info=read(ck/'size_complete.json')
    if info['step']!=k or info['stage']!=job.name or read(ck/'size_policy.json')['step']!=k:
        raise ValueError('wrong checkpoint')
    for name in ['model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt']:
        f=ck/'actor'/name
        if f.resolve()!=f or f.stat().st_size<1_000_000:
            raise ValueError(name)
    return k
