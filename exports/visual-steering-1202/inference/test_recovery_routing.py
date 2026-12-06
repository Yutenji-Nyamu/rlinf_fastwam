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
