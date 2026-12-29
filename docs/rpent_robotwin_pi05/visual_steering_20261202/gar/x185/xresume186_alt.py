"""Try two same-scene successful donors for basket 71 without overwriting prior results."""
from pathlib import Path
from unittest.mock import patch
import contextlib, os, subprocess, sys, traceback
import xresume186 as study


def worker(step, channel):
    import rebuild as sim

    folder, tape = sim.folder, sim.tape
    def other_folder(t, s, k=step, ch=channel):
        return folder(t, s, k, ch)
    def other_tape(t, s):
        return tape(t, s, step, channel)
    study.OUT = study.OUT/f'{step}-{channel}'
    with patch.object(sim, 'folder', other_folder), patch.object(sim, 'tape', other_tape):
        study.run(*study.CASES[0])


if __name__ == '__main__':
    if len(sys.argv) == 1:
        from cpu import AP, B, cfg
        env = dict(cfg, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        workers = [subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),str(ch)],
                    cwd=B/'rpent',env=env) for k,ch in [(200000,5),(177500,7)]]
        codes = [x.wait() for x in workers]
        sys.exit(int(any(codes)))
    try:
        with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
            worker(*map(int, sys.argv[1:]))
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
