"""Run a bounded, separate two-card sorting prompt experiment from a complete checkpoint."""
import os,sys
from pathlib import Path
from types import SimpleNamespace
from size_runtime import B,OUT
sys.path.insert(0,str(B/'training'))
from omegaconf import OmegaConf
from size_batch32_trial import launch
from size_official_cohort import read,save

def run():
    job=OUT/'training/prompt-task-256-cspd-muon'
    root=OUT/'checks/sorting-offload-256-v1'
    root.mkdir(exist_ok=True,parents=True)
    (root/'shared').mkdir(exist_ok=True)
    ckpt=job/'checkpoints/global_step_1600'
    assert (ckpt/'size_complete.json').is_file()
    cfg=OmegaConf.load(sorted(job.glob('launches/*/size_ranking.yaml'))[-1])
    cfg.actor.size_vision_trial_keys=True
    args=SimpleNamespace(checkpoint=ckpt,output=root,warmup=3,steps=8,profile=True,prompt_length=None)
    layers=list(cfg.actor.size_retained_layers)
    case,failure=launch(args,cfg,len(layers),16,layers=layers,case_name='paired',probe_kind='sorting-host')
    if failure:raise RuntimeError(failure)
    save(B/'public/size-sort-memory-comparison.json',read(case/'results.json'))
if __name__=='__main__':run()
