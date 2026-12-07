from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ops'))
from requeue_teacher_route import route_only_attempts, teacher_route_unavailable


def test_discovery_only_failure_can_be_retried(tmp_path):
    row=dict(status='natural_failure',failure={'recoverable':True},recovery_attempt_budget=2)
    runs=[tmp_path/f'recovery-{i:02d}' for i in (1,2)]
    for r in runs:
        r.mkdir();(r/'teacher-generation.log').write_text('RuntimeError: workspace routing discovery failed')
    assert route_only_attempts(tmp_path,row)==runs
    assert not route_only_attempts(tmp_path,dict(row,recovery_deferred=True))
    (runs[0]/'teacher_program.executed.py').write_text('pass')
    assert not route_only_attempts(tmp_path,row)
    assert route_only_attempts(tmp_path,row,include_env_resets=True)==runs[1:]


def test_normal_timeout_generated_program_and_receipt_are_distinct(tmp_path):
    log=tmp_path/'teacher-generation.log';log.write_text('timeout waiting for candidate')
    assert not teacher_route_unavailable(tmp_path)
    log.write_text('workspace routing discovery failed')
    for name in ('teacher.py','receipt.json'):
        mark=tmp_path/name;mark.write_text('ok')
        assert not teacher_route_unavailable(tmp_path)
        mark.unlink()
def test_pause_reuses_interrupted_teacher_only_for_the_saved_attempt(tmp_path):
    import json
    from natural_failure_pipeline import resume_paused_attempt
    case=tmp_path/'open_laptop'/'seed-100026'
    dest=case/'recovery-02'
    dest.mkdir(parents=True)
    (dest/'teacher_program.executed.py').write_text('def recover(p): return False')
    (dest/'unfinished-frames').write_text('970')
    snapshot=tmp_path/'data-freeze.json'
    latest=dict(name='recovery-02',receipt=False,observed_terminal=False)
    snapshot.write_text(json.dumps(dict(paused_at=1234.5,interrupted=[dict(task='open_laptop',seed=100026,attempts=[latest])])))
    assert resume_paused_attempt(case,case/'recovery-01',snapshot) is None
    saved=resume_paused_attempt(case,dest,snapshot)
    assert saved.read_text()=='def recover(p): return False'
    assert (saved.parent/'unfinished-frames').read_text()=='970'
    assert resume_paused_attempt(case,dest,snapshot)==saved
    dest.mkdir()
    (dest/'receipt.json').write_text('{}')
    assert resume_paused_attempt(case,dest,snapshot) is None
    assert (dest/'receipt.json').is_file()
