"""Server-side checks on isolated files. No live watcher, job or evaluation is modified."""
from contextlib import redirect_stdout
import io
import tempfile
from pathlib import Path
from unittest.mock import patch
import json
import relief197 as a


def test():
    g=a.GiB
    def budget(mode, partial=0, pending=0, before=False):
        return a.reserve('pi187_'+mode, 8*g, partial, 4*g, g//8, pending, before)
    assert budget('wait')==a.old.s.MIN_DATA
    assert budget('train')==9*g and budget('train',2*g)==7*g
    assert budget('train',before=True)==13*g and budget('mid150',2*g)==3*g
    assert budget('astra_native240',pending=156)==3*g
    assert budget('astra_native240',pending=4)==g+g//2
    assert budget('astra_native240')==budget('eval')==0
    assert a.reserve('pi187_train',15*g,0,g,0)==16*g
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root=Path(tmp)/'history'
        out=Path(tmp)/'index'
        root.mkdir()
        out.mkdir()
        with patch.object(a,'ROOT',root),patch.object(a,'OUT',out):
            for name in ('private.json','live.json'):
                (out/name).write_text('{}')
            files={}
            for name in ('a','b','c'):
                f=root/name
                f.write_bytes(name.encode()*4096)
                files[name]=[a.exact(f),a.digest(f)]
            v=out/'policy-001.json'
            v.write_text(json.dumps(dict(files=files)))
            ready=dict(root=a.exact_dir(root),parts={v.name:a.digest(v)},private=a.digest(out/'private.json'),public=a.digest(out/'live.json'))
            with patch.object(a.old.s,'busy',return_value=False):
                a.release_history(ready,lambda:False)
                assert len(list(root.iterdir()))==3
            with (root/'a').open('rb'):
                a.release_history(ready,lambda:True)
                assert len(list(root.iterdir()))==3
            (root/'a').write_bytes(b'changed')
            (root/'other').write_bytes(b'untouched')
            a.release_history(ready,lambda:(root/'b').exists())
            assert set(f.name for f in root.iterdir())=={'a','c','other'}
            (out/'private.json').write_bytes(b'changed')
            try:
                a.release_history(ready,lambda:True)
            except ValueError:
                pass
            else:
                raise AssertionError('must stop on changed receipt')
            assert (root/'c').is_file()
    print('ok: phase, forecast, in use, changed, unlisted, enough, archive seal')


if __name__=='__main__':
    test()
