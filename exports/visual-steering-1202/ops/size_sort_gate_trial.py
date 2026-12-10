"""Run the real 256-row sorting gate comparison at an evaluation boundary."""
from pathlib import Path
from types import SimpleNamespace
import sys
from size_runtime import B,OUT
sys.path.insert(0,str(B/'training'))
from omegaconf import OmegaConf
from size_batch32_trial import launch
from size_official_cohort import read,save

def run():
    root=OUT/'checks/sort-gate-26';(root/'shared').mkdir(parents=True,exist_ok=True)
    case=root/'paired'
    if (case/'outcome.json').is_file() and not (case/'results.json').exists():
        from datetime import datetime
        case.rename(root/('incomplete-'+datetime.now().strftime('%Y%m%d-%H%M%S')))
    if not (case/'results.json').exists():
        job=OUT/'training/prompt-task-256-cspd-muon'
        cfg=OmegaConf.load(sorted(job.glob('launches/*/size_ranking.yaml'))[-1])
        from omegaconf import open_dict
        with open_dict(cfg.actor):
            cfg.actor.size_sort_gate="native"
        cfg.actor.size_vision_trial_keys=True
        ckpt=job/'checkpoints/global_step_1600'
        args=SimpleNamespace(checkpoint=ckpt,output=root,warmup=3,steps=12,profile=False,prompt_length=None)
        layers=list(cfg.actor.size_retained_layers)
        case,error=launch(args,cfg,len(layers),16,layers=layers,case_name='paired',probe_kind='sorting-gate')
        if error:raise RuntimeError(error)
    save(B/'public/size-sort-gate-update.json',read(case/'results.json'))
if __name__=='__main__':
    try:
        run()
    finally:
        if (B/'public/size-sort-score-frequency.json').is_file():
            from size_sort_chunk_continuation import run as finish_missed_chunks
            finish_missed_chunks()
