"""Exercise worker deserialization on the existing Ray cluster without requesting GPUs."""
import json
import os
from pathlib import Path
import sys
import uuid
import ray
from omegaconf import OmegaConf
from endpoint141_runtime import actor_environment, add_endpoint_path


def main(driver, config):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert driver.is_file() and config.is_file()
    prior = json.loads(driver.read_bytes())
    assert prior["namespace"] == "VisualSteeringSftEndpoint141"
    cfg = OmegaConf.load(config)
    directory = Path(__file__).resolve().parent
    add_endpoint_path(cfg)
    env = actor_environment(cfg)
    env_vars = {str(k):str(v) for row in env.env_vars for k,v in row.items()}
    env_vars.update({"OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                     "CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1"})
    runtime = dict(py_executable=env.python_interpreter_path,env_vars=env_vars)
    from endpoint141_probe import Probe141
    from endpoint141_student import Fresh141

    @ray.remote(num_cpus=1,num_gpus=0,max_restarts=0)
    class Check:
        classes = (Probe141, Fresh141)
        def loaded(self):
            import sys
            import torch
            from pathlib import Path
            import os
            from endpoint141_runtime import actor_environment
            from endpoint141_recipe import make_config
            from endpoint141_direct import sample_pair, pair_bits, read_pair
            from torch.distributed.fsdp._runtime_utils import _cast_forward_inputs
            from endpoint141_probe import Probe141
            from endpoint141_student import Fresh141
            from targets140 import recipe
            from size_pools import build_loader
            from omegaconf import OmegaConf
            assert self.classes == (Probe141, Fresh141)
            assert not torch.cuda.is_available()
            names = ("endpoint141_probe","endpoint141_student","endpoint141_direct","endpoint141_bank",
                     "targets140","student140","mix140","bank140","gar_prefix130","size_worker")
            assert all(Path(sys.modules[k].__file__).parent == directory for k in names[:8])
            assert all(Path(sys.modules[k].__file__).parent.name=="training" for k in names[8:])
            target = directory/"first32.pt"
            payload = torch.load(target,map_location="cpu",weights_only=True,mmap=True)
            assert payload["smoke"] and len(payload["digests"])==32
            cfg = OmegaConf.load(config)
            assert recipe(cfg)==payload["recipe"] and not cfg.runner.resume_dir
            cfg.data.num_workers = 0
            matches = 0
            for rank in (0,1):
                loader, _ = build_loader(cfg, 2, rank, sequential_frames=32)
                obs, actions, _, keys = next(iter(loader))
                assert torch.equal(torch.as_tensor(keys),torch.arange(rank,32,2))
                pair = sample_pair(payload,(obs,actions,torch.full((16,),50),keys),
                                   int(cfg.actor.seed),rank,0)
                assert all(x.shape==(16,50,32) and torch.isfinite(x).all() for x in pair)
                _, kwargs = _cast_forward_inputs(torch.bfloat16,data=(obs,*pair_bits(*pair)))
                decoded = read_pair(*kwargs["data"][1:])
                assert all(torch.equal(x.view(torch.int32),y.view(torch.int32))
                           for x,y in zip(decoded,pair))
                matches += len(keys)
            # Exercise the formal recipe too, without building a driver or changing the queue.
            trial = make_config(config,directory,directory,target)
            full = actor_environment(trial)
            path, = [d.PYTHONPATH for d in full.env_vars if "PYTHONPATH" in d]
            assert path.split(os.pathsep)[0] == str(directory)
            return dict(cuda_visible=torch.cuda.device_count(), modules=list(names),
                        steps=trial.runner.max_steps, probe_has_method=hasattr(Probe141,"measure141"),
                        bank_rows=len(payload["digests"]), loader_rows_matched=matches,
                        fsdp_pair_bits_checked=matches)

    ray.init(address=prior["ray_address"],namespace="Endpoint141Check"+uuid.uuid4().hex,log_to_driver=False)
    try:
        actor = Check.options(runtime_env=runtime).remote()
        print("RAY141",json.dumps(ray.get(actor.loaded.remote(),timeout=140)),flush=True)
    finally:
        ray.shutdown()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
