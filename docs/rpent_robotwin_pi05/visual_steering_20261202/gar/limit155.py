"""Bound CFG input requests to eight before doubling, independent of simulator concurrency."""
from pathlib import Path
import os,sys,time,subprocess,json,signal,hashlib
from switch155 import W,S,M,D,TEST,read,write
def limit(s):
    hook='def run_fixed(service,rows,predict_group,normalizer):'
    assert s.count(hook)==1 and 'assert n<=8' in s
    return s.replace(hook,hook+"""
    if len(rows)>8:
        first=run_fixed(service,rows[:8],predict_group,normalizer)
        second=run_fixed(service,rows[8:],predict_group,normalizer)
        return first+second""")
def test(s):
    import ast
    tree=ast.parse(s)
    fn=next(d for d in tree.body if getattr(d,'name',None)=='run_fixed')
    fn.body=fn.body[:1]+ast.parse("return predict_group(rows)").body
    ns={}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'split','exec'),ns)
    for n in range(1,17):
        batches=[]
        def emit(rows):
            assert len(rows)<=8
            batches.append(len(rows));return list(rows)
        assert ns['run_fixed'](None,list(range(n)),emit,None)==list(range(n))
        assert len(batches)==1+(n>8)
def apply():
    src=D/'eval142_policy.py'
    original=src.read_text()
    if 'if len(rows)>8:' not in original:
        new=limit(original)
        test(new)
        write(W/'policy.original',original)
        write(src,new)
        assert src.read_text()==new
    test(src.read_text())
    print('verified 1..16 requests',flush=True)
    # Preserve the first failure, retry exclusively at the next boundary with the same seeds.
    failed=TEST/'w24'
    assert not (failed/'verified.json').exists()
    assert 'rejected 24' in (W/'control.log').read_text()
    assert len([x for x in failed.glob('lane-*.log')if 'RpcError: vla.predict:'in x.read_text()])==9
    if not (TEST/'failed24').exists():failed.rename(TEST/'failed24')
    current=M/'switch155.py'
    old=current.read_text()
    hook="if not (W/'choice.json').exists():bench(group)"
    assert old.count(hook)==1
    updated=old.replace(hook,"if not (W/'choice.json').exists() or not (W/'retried24.json').exists():\n            bench(group)\n            write(W/'retried24.json',dict(at=time.time()))")
    compile(updated,'retry','exec')
    write(W/'switch.original',old)
    write(current,updated)
    # An existing owner retries this dedicated, stateless tester on exit.
    def args(f):
        try:return (f/'cmdline').read_bytes().decode(errors='replace').split(chr(0))[:-1] if f.stat().st_uid==os.getuid() else []
        except OSError:return []
    proc,=[f for f in Path('/proc').glob('[0-9]*') if args(f)[-2:]==[str(current),'take']]
    parent=Path('/proc')/(proc/'stat').read_text().split(') ')[1].split()[1]
    assert args(parent)[-2:]==[str(M/'resume152.py'),'run']
    print('waiting for complete 16',proc,flush=True)
    for _ in range(36000):
        if (W/'choice.json').exists():
            assert args(proc)[-2:]==[str(current),'take'] and args(parent)[-2:]==[str(M/'resume152.py'),'run']
            assert not (W/'retried24.json').exists()
            assert (W/'bench16.json').is_file() or 'rejected 16' in (W/'control.log').read_text()
            assert not (S/'runtime-global_step_45000/verified.json').is_file()
            os.kill(int(proc.name),signal.SIGINT)
            print('16 finished, switching to 24',flush=True)
            return
        time.sleep(.1)
    raise TimeoutError('slot')
if __name__=='__main__':apply()
