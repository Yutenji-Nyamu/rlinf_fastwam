"""Isolated 192-episode cabinet benchmark. The default command only compiles.
Use 'control' and 'paired' only in explicitly reserved dual-card benchmark slots.
No production worker, task code, runtime or queue file is modified.
"""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

OPS = Path(__file__).resolve().parent


def stage(root, mode):
    runtime_ops = OPS
    if not (runtime_ops/'size_runtime.py').is_file():
        from importlib.util import find_spec
        runtime_ops = Path(find_spec('size_runtime').origin).resolve().parent
    runtime = (runtime_ops/'size_runtime.py').read_text(encoding='utf8')
    episode_path = runtime_ops.parent/'inference/size_eval_episode.py'
    episode = episode_path.read_text(encoding='utf8')
    target = 'str(B/"inference/size_eval_episode.py")'
    marker = '        cpu_pool=attach(active,3)'
    if runtime.count(target) != 1 or episode.count(marker) != 1:
        raise RuntimeError('Expected a single cabinet planning pool and one episode entry')
    prelude = f'import sys\nsys.path[:0]={list(dict.fromkeys((str(OPS), str(runtime_ops))))!r}\n'
    runtime = prelude + runtime.replace(target, repr(str(root/'run.py')))
    # Keep the verified screened reset and solver cache paths tied to the source.
    episode = prelude + f'__file__={str(episode_path)!r}\n' + episode
    if mode == 'paired':
        episode = episode.replace(marker, marker + """
        from sim_cpu79 import attach as enable_pair
        for ep in active:
            enable_pair(ep.task, 'paired', False)""")
    elif mode == 'gripper':
        episode = episode.replace(marker, marker + """
        from sim_control110 import install as active_gripper
        for ep in active:
            active_gripper(ep.task.robot)""")
    elif mode != 'control':
        raise ValueError(mode)
    for filename, source in (('size_runtime.py', runtime), ('run.py', episode)):
        compile(source, filename, 'exec')
        (root/filename).write_text(source, encoding='utf8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', nargs='?', choices=('check','control','paired'), default='check')
    opt = parser.parse_args()
    if opt.mode == 'check':
        for mode in ('control','paired'):
            with TemporaryDirectory(prefix='te109-') as tmp:
                stage(Path(tmp), mode)
        print('Both isolated episode variants compiled. No devices used.')
        return
    import sim_twin94_cache as runner
    with TemporaryDirectory(prefix='te109-') as tmp:
        stage(Path(tmp), opt.mode)
        base = runner.ROOT/f'te109-{opt.mode}'
        base.mkdir(exist_ok=True)
        with patch.object(runner.q, 'OPS', Path(tmp)), patch.object(runner, 'ROOT', base):
            runner.run('release')


if __name__ == '__main__':
    main()
