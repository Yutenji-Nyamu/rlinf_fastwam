"""Read-only regression for busy() on Linux. Arguments are the two guard source files."""
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch


def regression(space, tier):
    # No calls to cleanup, migration, marking, or the daemons' main functions.
    cases = dict(zombie=b'123 (python ) name) Z 1 0', sleeping=b'123 (python) S 1 0',
                 io_wait=b'123 (python) D 1 0', running=b'123 (python) R 1 0',
                 mismatch=b'456 (python) Z 1 0', malformed=b'123 (python) Z',
                 unknown=None)
    result = {}
    for case, raw in cases.items():
        class Proc:
            name = '123'
            def stat(self):
                return SimpleNamespace(st_uid=os.getuid())
            def __truediv__(self, entry):
                if entry == 'comm':
                    return SimpleNamespace(read_text=lambda: 'python')
                if entry == 'stat' and raw is not None:
                    return SimpleNamespace(read_bytes=lambda: raw)
                raise PermissionError(entry)
        with patch.object(Path, 'glob', return_value=[Proc()]):
            try:
                blocked = bool(space['busy']([]))
            except PermissionError:
                blocked = True
            held = tier['busy']()
        assert blocked == held == (case != 'zombie'), case
        result[case] = 'blocked' if held else 'skip'
    return result


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    print(json.dumps(regression(*(runpy.run_path(p) for p in sys.argv[1:]))))
