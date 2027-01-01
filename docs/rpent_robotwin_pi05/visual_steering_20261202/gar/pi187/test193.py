"""Read-only smoke test. Temporary folders stand in for the two output queues."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import mid150 as mid
from coverage193 import report
import astra193 as policy

def check_review(tmp):
    a = mid.a
    assert a.astra is policy and policy.current(mid.OUT)
    for end in [50000,100000]:
        assert not policy.current(a.U / f'ten-mid-gar187-five-{end}')
    for run in ['ten-gar187-five-200000','ten-gar182-five-180000']:
        assert policy.current(a.U / run)
    policy.bind(tmp, a.w.save)
    policy.bind(tmp, a.w.save)
    assert a.w.read(tmp/'astra-version.json')['version']==policy.REVIEW
    old = report(a.U/'ten-mid-gar187-five-100000')
    assert old['overall']==dict(n=240,before=197,now=197,gained=0,lost=0,calls=1172)
    assert len(set(a.manifest()))==240
    assert set(a.manifest())=={f'{t}-{s}-pi' for t,s,*_ in old['rows']}
    driver=a.live_driver(True)
    assert driver.variant=='production' and policy.PROFILE in driver.run.__code__.co_consts
    assert driver.prompt(2,160,'production')==driver.prompt(2,160,'pivot')
    print('panel, fingerprints, historical scores and 5 task routes OK')

def check_native(tmp):
    sys.path.insert(1,str(policy.W))
    import native192 as n
    import frames192
    b=n.base
    assert n.verified()
    bank=b.outline()
    # Keep this fixture stable both before and after the real switchover.
    old=[[r['t'],r['s']] for r in bank[:84]]
    todo=[[r['t'],r['s']] for r in bank[84:]]
    for t,s in old:
        path=tmp/f'{t}-{s}'
        path.mkdir()
        (path/'result.json').write_text('{}')
    def initial():
        b.n.save(tmp/'order191.json',dict(old=old,order=todo))
        for t in range(5):
            cfg=next(x for x in bank if x['t']==t)
            script=frames192.program(b.n.make(cfg,5+t%2,True))
            assert 'qpos192.jsonl' in script and 'frame_stat=attach(kit,runtime,' in script
            compile(script,'hook','exec')
    def fallback():
        assert (tmp/'capture-version.json').exists()
        initial()
    original=b.n.make
    with patch.object(n,'verified',return_value=True),patch.object(b,'D',tmp), \
         patch.object(b,'outline',return_value=bank),patch.object(b,'run',initial), \
         patch.object(b.n,'run',fallback):
        n.run()
        before=b.n.read(tmp/'capture-version.json')
        assert before['completed_before']==old and before['remaining_at_switch']==todo
        assert before['release']['version']==policy.NATIVE
        t,s=todo[0]
        (tmp/f'{t}-{s}').mkdir()
        (tmp/f'{t}-{s}'/'result.json').write_text('{}')
        n.run(tail=True)
        assert before==b.n.read(tmp/'capture-version.json')
        (tmp/'capture-version.json').unlink()
        n.run(tail=True)
        assert len(b.n.read(tmp/'capture-version.json')['completed_before'])==85
    assert b.n.make is original
    print('accelerated normal route and late resume OK; first split preserved')

if __name__=='__main__':
    with TemporaryDirectory() as name:
        check_review(Path(name))
        check_native(Path(name))
