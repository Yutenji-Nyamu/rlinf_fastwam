"""Produce the one-call q_owner patch; do not replace the live owner source."""
import argparse
import hashlib
import json
from pathlib import Path

ANCHOR = "        smoke=E/'smoke.json'\n"
HOOK = '''        if E.name == 'fastwam-expo56':
            import runpy
            runpy.run_path('/data/chenyiteng/deployment-20261202/visual-steering56/ops/formal_before_expo.py')['run_before_expo'](E)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.source.resolve() != args.output.resolve()
    original = args.source.read_bytes()
    source = original.decode()
    if HOOK not in source:
        assert source.count(ANCHOR) == 1, 'EXPO launch boundary changed'
        source = source.replace(ANCHOR, HOOK + ANCHOR, 1)
    assert source.count(HOOK) == 1
    compile(source, str(args.output), 'exec')
    args.output.write_text(source)
    print(json.dumps({'source': str(args.source), 'source_sha256': hashlib.sha256(original).hexdigest(),
                      'candidate': str(args.output), 'candidate_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      'sequence': ['existing_GRPO', 'sidney_language', 'sidney_visual', 'existing_EXPO'],
                      'live_owner_modified': False}))


if __name__ == '__main__':
    main()
