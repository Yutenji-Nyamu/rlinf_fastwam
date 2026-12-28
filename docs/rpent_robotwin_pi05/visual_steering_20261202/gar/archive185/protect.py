"""Pin the inference candidates and the final two-rank resume checkpoint without duplicating its allocation."""
import fcntl, hashlib, json, os
from pathlib import Path
U = Path(__file__).resolve().parent
models = U.parents[4].parents[1] / 'models'
job = models / 'cabinet-clean-192/gar182-five'
out = models / 'protected-eval/gar182-five-177500-20261228'
weight = 'actor/model_state_dict/full_weights.pt'
expected = {
    177500: '50736b154184c55d670aa9d16b9f99858536b820af9fa0d809ac557149639ea2',
    180000: 'c2d99248a76653a7852ce88008757ca48e0f73ee5362eff279f8d5fb1964e27e',
    200000: '30aaba322d68adf15f8dd4db4fd2e36bba9224d248743b3633b49d4b585db840',
}
def checksum(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8<<20), b''):
            h.update(b)
    return h.hexdigest()
def run():
    assert __debug__ and out.parent.resolve()==out.parent and out.parent.stat().st_uid==os.getuid()
    out.mkdir(exist_ok=True,mode=0o700)
    assert out.resolve()==out
    retention=json.loads((job/'retention118.json').read_bytes())
    assert retention['full']==[200000] and retention['best']==[177500] and set(retention['evaluation'])==set(expected)
    pinned={}
    for step,sha in expected.items():
        key=f'global_step_{step}'
        d=job/'checkpoints'/key
        names=[weight, 'size_policy.json']
        if step==200000:
            names+=['size_complete.json',*[f'actor/local_shard_checkpoint/checkpoint_rank_{r}.pt' for r in [0,1]]]
        else:names+=['inference-only.json']
        assert set(names)=={x.relative_to(d).as_posix() for x in d.rglob('*') if x.is_file()}
        assert json.loads((d/'size_policy.json').read_bytes())['step']==step
        for name in names:
            original=d/name
            f=out/key/name
            assert original.resolve()==original and f.resolve()==f and original.stat().st_uid==os.getuid()
            f.parent.mkdir(parents=True,exist_ok=True)
            if not f.exists():os.link(original,f)
            assert f.samefile(original)
            v=checksum(f)
            if name==weight:assert v==sha
            pinned[f'{key}/{name}']=v
        print(step,'verified',len(names),flush=True)
    for name in ['retention118.json','checkpoint-loss-history.json','recipe.json']:
        dst=out/name
        assert dst.resolve()==dst
        if not dst.exists():dst.write_bytes((job/name).read_bytes())
        assert dst.read_bytes()==(job/name).read_bytes()
        pinned[name]=checksum(dst)
    assert len(json.loads((out/'checkpoint-loss-history.json').read_bytes()))==400
    (out/'SHA256SUMS').write_text(''.join(f'{s}  {n}\n'for n,s in pinned.items()))
    (U/'protected.json').write_text(json.dumps(pinned,indent=2)+'\n')
if __name__=='__main__':
    with (U/'pin.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
