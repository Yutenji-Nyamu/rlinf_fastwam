"""CPU Ray import + isolated two-bank ordering/protection check. No training or queue edits."""
import os
from pathlib import Path
import json
import uuid
from train142 import prepare
import ray


def check_banks():
    import tempfile
    import torch
    import train142_cache as split
    from unittest.mock import patch
    from gar_shared130 import SharedPrefix,SHAPE
    from size_shared_vision import SharedFrames,FEATURE_SHAPE
    with tempfile.TemporaryDirectory() as tmp, patch.object(split,'RAW',2), patch.object(split,'REC',2):
        root=Path(tmp)
        banks=[SharedFrames(root,dict(frames=2,source=k)) for k in (0,1)]
        vis=split.Frames(*banks)
        ids=[0,3,1,2]
        feat=torch.arange(4,dtype=torch.float).view(4,1,1).expand(4,*FEATURE_SHAPE).bfloat16()
        for v in range(3):
            vis.publish(ids,v,feat+v)
        assert vis.all_present(ids) and torch.equal(vis.fetch(ids[::-1],1),(feat+1).flip(0))
        prefix=split.Prefix(*[SharedPrefix(root,dict(frames=2,source=k,kv=True)) for k in (0,1)])
        stage=torch.empty(4,*SHAPE,dtype=torch.bfloat16)
        keys=[(i,b'instruction') for i in ids]
        ok,missing=prefix.prepare(keys,stage)
        assert not ok and len(missing)==4
        prefix.update((key,torch.full(SHAPE,i,dtype=torch.bfloat16)) for i,key in enumerate(keys))
        assert prefix.prepare(keys[::-1],stage)==(True,{})
        assert all(bool((row==3-i).all()) for i,row in enumerate(stage))
        assert not prefix.prepare([(0,b'wrong')],stage[:1])[0] and prefix.report()['conflicts']==1
        return True


def main(path):
    from train142_worker import One142
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    _,cfg=prepare('probe')
    env=cfg.cluster.node_groups[0].env_configs[0]
    variables={str(k):str(v) for row in env.env_vars for k,v in row.items()}
    variables.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    @ray.remote(num_cpus=1,num_gpus=0,max_restarts=0)
    class Check:
        cls=One142
        def verify(self):
            import torch
            from train142_worker import One142
            from train142_data import metadata
            from train142_preflight import check_banks
            assert not torch.cuda.is_available() and self.cls is One142
            return dict(loaded=One142.__name__,starts=len(metadata(cfg).priority),cache=check_banks())
    ray.init(address=json.loads(path.read_bytes())['ray_address'],
             namespace='GAR142CPUTest'+uuid.uuid4().hex,log_to_driver=False)
    try:
        actor=Check.options(runtime_env=dict(py_executable=env.python_interpreter_path,env_vars=variables)).remote()
        print('RAY142',json.dumps(ray.get(actor.verify.remote(),timeout=140)),flush=True)
    finally:
        ray.shutdown()


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
