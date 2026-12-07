"""Admit successful matched recovery replays through the same loader as queued recoveries."""
import argparse
import fcntl
from pathlib import Path

from size_dev_recovery import read, save
from size_feedback_round import completed_results, process, snapshot
from size_runtime import OUT


def admit(label, witness):
    feedback = OUT / 'feedback' / label
    index = read(feedback/'inputs.json')
    source = read(witness/'native-success.json')
    replay = read(witness/'replay.json')
    item = next(i for i in index['items'] if source['source'] in i['origins'] and i['seed']==source['seed'])
    if item['success'] or not source['native_success'] or replay['prefix']!=source['prefix'] or replay['source']!=source['source']:
        raise ValueError('Recovery lineage does not match the failed source trajectory')
    cache = feedback.parent/'cases'
    case = cache/item['scene']
    case.mkdir(parents=True, exist_ok=True)
    with (case/'retry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory = case/('attempt-witness-'+witness.parent.name)
        if not directory.exists():
            directory.symlink_to(witness.resolve(),target_is_directory=True)
        elif directory.resolve()!=witness.resolve():
            raise ValueError('Conflicting witness for this case')
        answer=process(item,cache,5)
        if answer['status']!='recovered':
            raise RuntimeError(answer)
        save(case/'feedback.json',answer)
        snapshot(feedback,index['items'],completed_results(cache,index['items']),len(index['seeds'])*len(index['conditions']))
        print(item['scene'], answer['status'], sum(b-a for a,b in answer['pools']['recovery']['spans']),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('label')
    cli.add_argument('witness',type=Path,nargs='+')
    args=cli.parse_args()
    for path in args.witness:
        admit(args.label,path)
