"""Read existing wave logs and the rolling checkpoint of a bottle training run."""
import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def completed(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith('}')]


def wave_timing(wave):
    op = wave['timed_operations']
    return dict(time=wave['time'], mode=wave['mode'], startup_to_end_s=wave['seconds_with_startup'],
                reward_s=op['reward'], physics_s=op['physics'], render_s=op['render'],
                reset_s=wave['reset_wall_s'], control_s=wave['action_seconds']-op['physics']-op['reward'],
                launch_s=wave['seconds_with_startup']-wave['reset_wall_s']-wave['rollout_seconds'])


def collect(deployment):
    plan = read_json(deployment/'plan.json')
    by_card = {}
    for gpu in plan['gpus']:
        root = deployment/f'native-g{gpu}'
        progress = read_json(root/'progress.json')
        waves = [w for w in completed(root/'timing.jsonl') if w.get('event') == 'wave_complete']
        groups = completed(root/'completed-waves.jsonl')
        workers = {}
        for shard in sorted(deployment.glob(f'native-g{gpu}-p[0-9]*')):
            if not shard.is_dir():
                continue
            history = [w for w in completed(shard/'timing.jsonl') if w.get('event') == 'wave_complete']
            workers[shard.name.split('-p')[-1]] = [
                dict(time=w['time'], mode=w['mode'], reward_s=w['timed_operations']['reward'],
                     enabled=w.get('bottle_geometry', {}).get('reuse_bottle_step', False))
                for w in history[-30:]]
        by_card[str(gpu)] = dict(
            current=dict(mode=progress.get('mode'), phase=progress.get('phase'), max_step=max(progress.get('counts') or [0])),
            waves=[wave_timing(w) for w in waves[-30:]],
            groups=[dict(time=g['time'], mode=g['mode'], episodes=len(g['rows']),
                         success=sum(bool(e['success']) for e in g['rows']), actions=sum(e['actions'] for e in g['rows']))
                    for g in groups[-30:]], workers=workers)
    checkpoints = []
    for marker in sorted(Path(plan['run']).glob('*/checkpoints/global_step_*/dojo-complete.json')):
        cp = read_json(marker)
        weights = marker.parent/'actor/model_state_dict/full_weights.pt'
        cp['full_weights_bytes'] = weights.stat().st_size if weights.is_file() else 0
        cp['ranks_bytes'] = [p.stat().st_size for p in sorted(marker.parent.rglob('checkpoint_rank*.pt'))]
        checkpoints.append(cp)
    return dict(checkpoints=checkpoints, cards=by_card)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('deployment', type=Path)
    print(json.dumps(collect(p.parse_args().deployment)))
