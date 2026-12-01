"""Compare two ordinary training rounds from their native wave and checkpoint logs."""
import argparse
import json
from pathlib import Path


def extract(snapshot, step):
    checkpoint = next(c for c in snapshot['checkpoints'] if c['step'] == step)
    assert checkpoint['full_weights_bytes'] > 0 and len(checkpoint['ranks_bytes']) == 2
    assert min(checkpoint['ranks_bytes']) > 0

    def last_two(rows):
        selected = [r for r in rows if r['time'] <= checkpoint['time']][-2:]
        if len(selected) != 2 or any(r['mode'] != 'train' for r in selected):
            raise ValueError(f'Round {step} requires two training waves and no independent evaluation')
        return selected

    batches = [[], []]
    for gpu, card in snapshot['cards'].items():
        groups = {g['time']: g for g in last_two(card['groups'])}
        workers = {sid: last_two(history) for sid, history in card['workers'].items()}
        assert len(workers) == 4
        for i, wave in enumerate(last_two(card['waves'])):
            group = groups[wave['time']]
            assert group['episodes'] == 64
            start = wave['time'] - wave['startup_to_end_s']
            worker_rows = [workers[sid][i] for sid in sorted(workers)]
            assert all(start <= w['time'] <= wave['time'] for w in worker_rows)
            parts = {k:wave[k] for k in ('launch_s','reset_s','physics_s','control_s','reward_s','render_s')}
            batches[i].append(dict(gpu=int(gpu), start=start, end=wave['time'], parts=parts,
                                   episodes=group['episodes'], success=group['success'], actions=group['actions'],
                                   workers=[dict(enabled=w['enabled'], reward_s=w['reward_s']) for w in worker_rows]))
    return dict(checkpoint=checkpoint, batches=batches)


def metrics(run):
    batches = run['batches']
    cards = [c for batch in batches for c in batch]
    workers = [w for c in cards for w in c['workers']]
    assert len(workers) == 16 and sum(c['episodes'] for c in cards) == 256
    actions = sum(c['actions'] for c in cards)
    first = min(c['start'] for c in batches[0])
    last = max(c['end'] for c in batches[-1])
    end = run['checkpoint']['time']
    critical = [max(batch, key=lambda c: c['end']) for batch in batches]
    parts = {key:sum(c['parts'][key] for c in critical) for key in critical[0]['parts']}
    parts['other_sampling_s'] = last-first-sum(parts.values())
    return dict(step=run['checkpoint']['step'], episodes=256, success=sum(c['success'] for c in cards), actions=actions,
                enabled_worker_waves=sum(w['enabled'] for w in workers), worker_waves=len(workers),
                reward_s=parts['reward_s'], sampling_parts=parts,
                worker_reward_s_per_1000_actions=sum(w['reward_s'] for w in workers)*1000/actions,
                sampling_s=last-first, update_and_save_s=end-last, round_s=end-first)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('before_step', type=int)
    parser.add_argument('after', type=Path)
    parser.add_argument('after_step', type=int)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    runs = {}
    for name, path, step in [('before',args.before,args.before_step), ('after',args.after,args.after_step)]:
        run = extract(json.loads(path.read_text(encoding='utf-8-sig')), step)
        runs[name] = dict(metrics=metrics(run), **run)
    assert runs['before']['metrics']['enabled_worker_waves'] == 0 and runs['after']['metrics']['enabled_worker_waves'] == 16
    args.output.write_text(json.dumps(runs, indent=2)+'\n', encoding='utf-8')
