"""One versioned model/effort choice per data-engine role."""
import json
from dataclasses import replace
from pathlib import Path

def role_config(role):
    return json.loads(Path(__file__).with_suffix('.json').read_text())[role]

def online_config(task, seed, collection_root=None):
    config = role_config('online')
    path = Path(__file__).with_name('online_effort_trial.json')
    if path.is_file():
        trial = json.loads(path.read_text())
        if (trial.get('status')!='complete' and str(collection_root)==trial.get('collection_root')
                and task==trial['task'] and seed in trial['low_seeds']):
            return {**config, 'effort': 'low'}
    return config

def recovery_trial_effort(snapshot):
    trial=Path(__file__).with_name('recovery_effort_trial.json')
    if not trial.exists():return None
    setting=json.loads(trial.read_text())
    task_root=Path(setting['collection_root'])/setting['task']
    paths={task_root/f'seed-{seed}'/f"recovery-{setting['attempt']:02d}" for seed in setting['seeds']}
    return setting['effort'] if Path(snapshot).resolve() in paths else None

def probe_config(role,*,model=None,effort=None):
    from rpent.planner.codex import build_probe_config
    selected=dict(role_config(role))
    if model:selected['model']=model
    if effort:selected['effort']=effort
    config=build_probe_config()
    overrides=tuple(v for v in config.config_overrides if not v.startswith('model_reasoning_effort='))
    return replace(config,config_overrides=overrides+(f'model_reasoning_effort="{selected["effort"]}"',)),selected
