"""Retry only the missing recovery sample through the accepted owned slot."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

b = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
r = b / 'slot-07-1203'
r.mkdir(exist_ok=True)
assert not (r / 'queued.json').exists()
(r / 'pose_job.py').write_bytes((b / 'slot-06-1203/pose_job.py').read_bytes())
spec = next(x for x in json.loads((b / 'slot-06-1203/commands.json').read_text())
            if x['name'] == 'controlled-drop-recovery')
spec.update(name='reference-guided-drop-recovery', timeout=1000)
argv = spec['argv']
argv[argv.index('--output-dir') + 1] = str(b / 'results/recovery-1203-02')
argv[argv.index('--teacher-script') + 1] = str(b / 'inference/reference_recovery_teacher.py')
argv[argv.index('--teacher-wait-seconds') + 1] = '0'
(r / 'commands.json').write_text(json.dumps([spec], indent=2))
program = b / 'inference/reference_recovery_teacher.py'
compile(program.read_bytes(), str(program), 'exec')
program.with_suffix('.json').write_text(json.dumps(dict(
    annotator='root Codex',
    proposal_source='actual dropped-object snapshot and successful reference actions 63/142',
    recovery_instruction='Regrasp the fallen blue soap with the left arm, lift it, and place it to the left of the green toy car; then open the gripper.',
    rationale='Observed soap XY, reference grasp height and release pose, and original expert 0.1m approach/lift. The first server Codex proposal timed out after 150s.',
    source_sha256=hashlib.sha256(program.read_bytes()).hexdigest(),
), indent=2))
source = (b / 'ops/retry_sft_precision.py').read_text()
assert "r=b/'slot-04'" in source and "b/'slot-03/released.json'" in source
source = source.replace("r=b/'slot-04'", "r=b/'slot-07-1203'")
source = source.replace("b/'slot-03/released.json'", "b/'slot-06-1203/released.json'")
source = source.replace("(b/'slot-03/pose_job.py')", "(b/'slot-06-1203/pose_job.py')")
line = " (r/'commands.json').write_text(json.dumps([json.loads((b/'ops/sft-command.json').read_text())],indent=2))"
assert source.count(line) == 1
source = source.replace(line, " assert (r/'commands.json').is_file()")
source = source.replace('deadline=time.monotonic()+1500', 'deadline=time.monotonic()+1800')
helper = r / 'arm_after_slot6.py'
helper.write_text(source)
with (r / 'arm.log').open('x') as log:
    p = subprocess.Popen([sys.executable, '-uB', str(helper)], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
receipt = dict(pid=p.pid, wait_for='slot-06-1203/released.json and original formal owner',
               commands=[spec], teacher_sha256=hashlib.sha256(program.read_bytes()).hexdigest())
(r / 'prepared.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
