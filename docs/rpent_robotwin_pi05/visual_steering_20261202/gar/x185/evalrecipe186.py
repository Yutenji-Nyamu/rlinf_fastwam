"""Generate the terminal X186 evaluator from the installed X185b128 deck.

main(M/'x185b128', M/'x186') installs only evaluator files. The queue
owner already has the GPU lease and calls eval185.evaluate() from X186.
"""
from pathlib import Path
import hashlib
import os
import sys

FILES = ('eval185.py','evalprep.py','evalsolver.py','evalfollow.py','infer185.py','inferrpc.py')


def replace(code, old, new):
    if code.count(old)!=1:
        raise ValueError(('unexpected template',old,code.count(old)))
    return code.replace(old,new)


PANEL = """
            # All five channels share the same 48 native-X scenes per task.
            compact = []
            for t in range(5):
                run(t,48,lanes)
                b = mid.bank(t)
                seeds = mid.PANEL[t]['seeds']
                native = H/'native186/scores'/str(t)/'native.json'
                reference = {}
                if native.exists():
                    result = read(native)
                    assert result['task']==w.TASKS[t]
                    reference = {r['seed']:bool(r['success']) for r in result['cases']}
                    assert set(reference)==set(seeds)
                scores = []
                for mode,base,channels in [('reactive',primary,[5,6,7,8]),('autonomous',plain,[5])]:
                    for ch in channels:
                        left,rr = w.receipts(base,t,[ch],seeds,rev,b)
                        assert not left and [r['seed'] for r in rr]==seeds
                        assert all(r['space']=='ee' and r['reactive']==(mode=='reactive') and
                                   r['settle']==200 and r['text']==b['by_seed'][str(r['seed'])]['text']
                                   for r in rr)
                        wins = [r['seed'] for r in rr if r['success']]
                        item = dict(mode=mode,ch=ch,n=len(rr),success=len(wins),
                            stable=sum(r['success'] and r['stable'] for r in rr),
                            failures=[r['seed'] for r in rr if not r['success']])
                        if reference:
                            item.update(native=sum(reference.values()),
                                rescued_vs_native=[s for s in wins if not reference[s]],
                                lost_vs_native=[s for s in item['failures'] if reference[s]])
                        scores.append(item)
                compact.append(dict(task=w.TASKS[t],bank=b['sha256'],seeds=seeds,scores=scores))
                partial = dict(revision=rev,rollouts=240*len(compact),tasks=compact)
                save(folder/'panel48.json',partial)
                print('X186 panel',w.TASKS[t],[(v['mode'],v['ch'],v['success']) for v in scores],flush=True)
            assert sum(s['n'] for task in compact for s in task['scores'])==1200
"""

ENTRY = """
def evaluate():
    # dispatch186 retains the owner's existing lock throughout this call.
    assert __debug__ and w.CARDS==(5,6)
    assert (w.D/'pause').exists() and not (A/'hold.eval').exists()
    finished=read(OUT/'run/done.json')
    assert finished['version']==186 and finished['step']==30000
    ckpt=OUT/'run/step-030000.pt'
    root=OUT/'eval'/ckpt.stem
    with ckpt.open('rb') as f:
        rev=hashlib.file_digest(f,'sha256').hexdigest()
    if not (root/'done.json').exists():
        root.mkdir(parents=True,exist_ok=True)
        w.idle()
        original=(w.launch,w.note)
        try:
            with tempfile.TemporaryDirectory(dir='/tmp',prefix='x186-') as spot, \\
                 patch.dict(os.environ,{'X185_SOCKET':spot}):
                _evaluate(ckpt,root,rev)
        finally:
            w.launch,w.note=original
    record=read(root/'done.json')
    panel=read(root/'scores/panel48.json')
    assert record['revision']==panel['revision']==rev and panel['rollouts']==1200
    assert (record['rollouts'],record['groups'],record['outputs'])==(1200,778,3215)
    summary=dict(record,step=30000,version=186,panel48=panel['rollouts'],path=str(root))
    save(OUT/'eval/done186.json',summary)
    return summary


if __name__=='__main__':
    if sys.argv[1:]==['--prepare-only']:
        print(stage(),PY,XPY)
    elif len(sys.argv)==1:
        print(evaluate())
    else:
        raise ValueError(sys.argv[1:])
"""


def build(name, code):
    if name=='infer185.py':
        code=replace(code, "handoff182/x185b128'", "handoff182/x186'")
        start=code.index('def sparse(fk,goals):')
        stop=code.index('def predict(',start)
        code=code[:start]+'from goals186 import sparse\n\n'+code[stop:]
    elif name=='eval185.py':
        code=replace(code,"OUT=H/'x185b128'", "OUT=H/'x186'")
        code=replace(code,'import eval182 as w',
                     'import eval182 as w\nimport half182 as mid\nfrom unittest.mock import patch')
        code=replace(code,'def evaluate(ckpt,root,rev):','def _evaluate(ckpt,root,rev):')
        code=replace(code,'                return w.group(primary,t,',
                     "                with mid.match(t,w.D/'tasks'/w.TASKS[t]/'bank.json'):\n"
                     "                    return w.group(primary,t,")
        start=code.index("            lanes=read(cap)['lanes']\n")
        end=code.index("            save(folder/'done.json'",start)
        code=code[:start]+"            lanes=read(cap)['lanes']\n"+PANEL+"""
            rows=[dict(task=i,**s) for i,t in enumerate(compact) for s in t['scores']]
            n=sum(r['n'] for r in rows)
            assert n==1200 and len(rows)==25 and all(r['n']==48 for r in rows)
            save(folder/'scores.json',rows)
"""+code[end:]
        code=code.replace('4800','1200')
        code=code[:code.index('def main():')]+ENTRY
    compile(code,name,'exec')
    return code


def main(source_dir,dest_dir):
    source,dest=map(lambda p:Path(p).resolve(),(source_dir,dest_dir))
    if source==dest or dest.name!='x186':
        raise ValueError('expected separate x186 destination')
    files=FILES+(('evalcheck.py',) if (source/'evalcheck.py').is_file() else ())
    payload={name:build(name,(source/name).read_text(encoding='utf-8')).encode() for name in files}
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in payload.items():
        target=dest/name
        temp=dest/f'.{name}.{os.getpid()}'
        temp.write_bytes(data)
        temp.replace(target)
    return {name:hashlib.sha256(data).hexdigest() for name,data in payload.items()}


if __name__=='__main__':
    print(main(*sys.argv[1:]))
