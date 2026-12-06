"""Compare teacher routes and separate executed attempts, timeouts and pre-action failures."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def snapshot(root, start, end):
    by_route = defaultdict(Counter)
    by_task = defaultdict(Counter)
    errors = Counter()
    examples = defaultdict(list)
    affected = {}
    completed = set()
    successes = set()
    for attempt in root.glob('*/seed-*/recovery-0[1-3]'):
        case = attempt.parent
        task, seed = case.parent.name, int(case.name.split('-')[-1])
        terminal = next((attempt / name for name in ('receipt.json', 'error.json', 'process-timeout.json')
                         if (attempt / name).is_file()), None)
        if terminal is None or not start <= terminal.stat().st_mtime < end:
            continue
        meta = read(attempt / 'teacher_program.executed.json')
        model = meta.get('model_configuration', {})
        route = model.get('model', 'unattributed') + '/' + str(model.get('effort') or 'code')
        outcome = read(terminal)
        error = outcome.get('error', '')
        if not meta:
            route = 'before_program'
            result = 'pre_execution_failure'
        elif terminal.name == 'process-timeout.json':
            result = 'wall_timeout'
        elif terminal.name == 'error.json':
            result = 'program_error'
        elif outcome.get('successful_teacher_candidate'):
            result = 'native_success'
            successes.add((task, seed))
        elif outcome.get('has_corrective_action'):
            result = 'native_unsuccessful'
        else:
            result = 'zero_motion'
        if meta:
            completed.add((task, seed))
        by_route[route][result] += 1
        by_task[task][result] += 1
        if error:
            errors[error[:250]] += 1
        script = attempt / 'teacher_program.executed.py'
        if meta and error == "AttributeError: 'dict' object has no attribute 'data'":
            key = f'{task}/{seed}'
            affected.setdefault(key, []).append(attempt.name)
        if meta and result in ('program_error', 'zero_motion') and len(examples[task]) < 8:
            calls = read(attempt / 'native-teacher-calls.json')
            examples[task].append(dict(seed=seed, attempt=attempt.name, result=result, error=error[:170],
                                       calls=calls, issued_program=script.is_file()))
    return dict(window=[datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds') for t in (start, end)],
                basis='Terminal file time for numbered queue attempts. Counts each attempt once. Targeted replays are separate.',
                by_route=by_route, by_task=by_task, unique_executed_scenes=len(completed),
                unique_saved_scenes=len(successes), errors=errors, data_interface_affected=affected, examples=examples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--end', required=True, type=datetime.fromisoformat)
    parser.add_argument('--hours', type=float, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(read(BASE / 'collection-queue.json')['output'])
    end = args.end.timestamp()
    report = snapshot(root, end - args.hours * 3600, end)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(by_route=report['by_route'], errors=report['errors'])))
