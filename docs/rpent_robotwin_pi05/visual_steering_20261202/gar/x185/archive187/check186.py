"""After obtaining the release directory and the 50k model, verify them offline. CPU and NumPy only."""
from pathlib import Path
import numpy as np
import json,hashlib,io,zipfile,sys,collections
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as r:
        for b in iter(lambda:r.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def audit(d,model,original_fast=None):
    inv=json.loads((d/'inventory.json').read_bytes())
    summary={'model':sha(model),'total':{},'same_seeds':False}
    assert summary['model']==inv['revision']
    assert len(inv['files'])==13
    for n,it in inv['files'].items():
        assert n==Path(n).name and (d/n).stat().st_size==it['bytes'] and sha(d/n)==it['sha256']
    with zipfile.ZipFile(d/'runtime.zip')as z:
        py=0;files=json.loads(z.read('original-digests.json'))
        assert len(files)==inv['stats']['runtime']['assets']
        for k in files:
            if k.endswith('.py'):
                compile(z.read(k),k,'exec');py+=1
        assert hashlib.sha256(z.read('review146/xlong186/evalext/eval142clock.npz')).hexdigest()=='3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40'
        summary['compiled_sources']=py
    with zipfile.ZipFile(d/'train50.zip')as z:
        plan=json.loads(z.read('prepared50.json'))
        panel=json.loads(z.read('panel48.json'))['tasks']
        assert len(panel)==5
        for k,s in [('actions','actions_sha256'),('draws50','draws'),('proprio','proprio_sha256')]:
            raw=z.read(k+'.npy');assert hashlib.sha256(raw).hexdigest()==plan[s]
        draws=np.load(io.BytesIO(z.read('draws50.npy')))
        assert draws.size==plan['windows']==plan['batch']*plan['steps']==12800000
        # The released copy substitutes the fast disk root. Validate this exact public hash on any machine.
        table=z.read('effective.json')
        assert hashlib.sha256(table).hexdigest()=='5b7459983675552344d4b8f608aac859fc75a535dcbb84700a410098275dc429'
        assert len(json.loads(table)['items'])==table.count(b'<FAST>')==124
        if original_fast:
            assert hashlib.sha256(table.replace(b'<FAST>',str(original_fast).encode())).hexdigest()==plan['effective_sha256']
            summary['original_paths_verified']=True
        summary['draws']=int(draws.size)
    with zipfile.ZipFile(d/'follow.zip')as z:
        sets=[]
        for i in (30000,48500,50000):
            doc=json.loads(z.read(str(i)+'/report.json'))
            assert len(doc['rows'])==778 and doc['revision']==inv['stats']['follow'][str(i)]['revision']
            with np.load(io.BytesIO(z.read(str(i)+'/raw.npz')))as a:
                assert len(a.files)==3215
                sets.append(set(a.files))
        assert sets[0]==sets[1]==sets[2]
        summary['follow_outputs']=sum(map(len,sets))
    for mode in ('autonomous','reactive'):
        totals=collections.Counter()
        for t,p in enumerate(panel):
            with zipfile.ZipFile(d/f'{mode}-{t}.zip')as z:
                assert len(z.namelist())==144
                assert len(set(it['seed'] for it in p['rows']))==len(p['rows'])==48
                for it in p['rows']:
                    path=str(it['seed'])+'/'
                    r=json.loads(z.read(path+'result.json'))
                    assert r['checkpoint']==summary['model'] and r['success']==it[mode] and r['task']==p['task']
                    assert r['seed']==it['seed']and r['complete'] and r['settle']==200
                    totals.update(n=1,success=int(r['success']),retained=int(r['stable']and r['success']))
                    for v in z.read(path+'reaction.jsonl').splitlines():json.loads(v)
                    with np.load(io.BytesIO(z.read(path+'tape.npz')))as tape:
                        assert set(tape.files)==set(r['hashes'])and len(tape['states'])==r['steps']+1
                        for k,val in r['hashes'].items():
                            assert hashlib.sha256(tape[k].tobytes()).hexdigest()==val
                        totals['arrays']+=len(tape.files)
        assert totals['n']==240 and totals['arrays']==2400
        summary['total'][mode]=dict(totals)
    summary['same_seeds']=True
    print(json.dumps(summary,ensure_ascii=False,indent=1))
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else None)
