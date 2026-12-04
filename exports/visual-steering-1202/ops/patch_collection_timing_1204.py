"""Add opt-in per-chunk timing to the existing native capture loop, without changing actions."""
from pathlib import Path
import hashlib,json
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
p=B/'rpent/robots/robotwin/rlinf_env.py';s=p.read_text();before=hashlib.sha256(s.encode()).hexdigest()
if 'RPENT_CAPTURE_TIMING' not in s:
    s=s.replace('        executed = 0\n        with sub_env.lock:',
        '        from time import perf_counter\n        timings = [] if capture_dir and environ.get("RPENT_CAPTURE_TIMING") == "1" else None\n        executed = 0\n        with sub_env.lock:')
    s=s.replace('                before = status["take_action_cnt"]\n',
        '                before = status["take_action_cnt"]\n                t0 = perf_counter() if timings is not None else 0\n')
    s=s.replace('                sub_env.task.take_action(action, action_type=action_type)\n',
        '                t1 = perf_counter() if timings is not None else 0\n                sub_env.task.take_action(action, action_type=action_type)\n                t2 = perf_counter() if timings is not None else 0\n')
    s=s.replace('                per_step.append(step_info)\n',
        '                if timings is not None:\n                    timings.append([t1-t0, t2-t1, perf_counter()-t2])\n                per_step.append(step_info)\n')
    s=s.replace('        # venv.get_obs() re-acquires sub_env.lock; read it outside the lock.\n',
        '        if timings:\n            with (Path(capture_dir) / "capture-timing.jsonl").open("a") as log:\n                log.write(json.dumps({"action_start": int(labels.get("action_start", before-executed+1)), "steps": executed, "capture_action_write_seconds": timings}) + "\\n")\n        # venv.get_obs() re-acquires sub_env.lock; read it outside the lock.\n')
    assert 'timings.append' in s
    compile(s,str(p),'exec');p.write_text(s)
print(json.dumps(dict(path=str(p),before_sha256=before,after_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
