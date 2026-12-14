"""One-shot reconciliation for this release. Never reads a live trainer or modifies raw artifacts."""
import csv, io, tarfile, subprocess, sys
from paired_runs_archive import *

GROUPS={
    DATA:['catalogue-update','eval-index','reports','drawer-evals','sorting-evals','legacy-evals','dev-evals','supplement-evals','attempts']}
DEST='docs/rpent_robotwin_pi05/visual_steering_20261202/archive-261214/receipts'
def expected():
    return {part:repo for repo,parts in GROUPS.items()for part in parts}
def received():
    return {part:read(RECORD/'receipts'/(part+'.json')) for part in expected()if (RECORD/'receipts'/(part+'.json')).is_file()}
def validate(receipts, online=True):
    missing=[]
    totals={}
    docs={}
    for repo,keys in GROUPS.items():
        files={}
        if online:tree=remote(repo,'dataset')
        for key in keys:
            if key not in receipts:
                missing.append(key)
                continue
            row=receipts[key]
            assert row['repo']==repo
            out=io.StringIO()
            w=csv.writer(out,lineterminator='\n')
            w.writerow(('sha256','bytes','path'))
            for path,entry in sorted(row['verified'].items()):
                assert re.fullmatch(r'[\w.\-/]+',path) and '..' not in path
                assert re.fullmatch('[a-f0-9]{64}',entry['sha256'])
                if key!='catalogue-update' and path in receipts.get('catalogue-update',{}).get('verified',{}):
                    continue
                assert files.setdefault(path,entry)==entry
                if online:
                    assert tree.get(path,{}).get('Sha256')==entry['sha256'] and int(tree[path]['Size'])==entry['bytes'],(key,path)
                w.writerow((entry['sha256'],entry['bytes'],path))
            docs[key+'.csv']=out.getvalue().encode()
        totals[repo]=dict(files=len(files),bytes=sum(x['bytes'] for x in files.values()),
                          verified=[p for p in keys if p in receipts])
    d=dict(snapshot='261214',scope='drawer and sorting data only',complete=not missing,repositories=totals,awaiting_verification=missing)
    docs['status.json']=(json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode()
    return docs,d
def send(receipts):
    docs,d=validate(receipts)
    name='paired-runs-261214-verified'
    with tarfile.open(Q/(name+'.tgz'),'w:gz')as tf:
        for path,blob in docs.items():
            assert len(blob)<500000
            t=tarfile.TarInfo(DEST+'/'+path)
            t.size=len(check(blob))
            tf.addfile(t,io.BytesIO(blob))
    write(Q/(name+'.json'),dict(paths=[DEST+'/'+p for p in docs],message='Record verified public RoboTwin archive parts (%d of %d)'%(len(receipts),len(expected()))))
    out=subprocess.check_output(['/usr/bin/python3','-B',str(Q/'b13_git_publish.py'),name],cwd=Q,text=True)
    result=json.loads(out.strip().splitlines()[-1])
    print('VERIFIED',len(receipts),result['head'],flush=True)
    write(RECORD/'git-status.json',dict(**d,**result))

def main():
    initial=received()
    if '--once' in sys.argv:
        send(initial)
        return
    for _ in range(1440):
        try:
            r=received()
            state=read(RECORD/'git-status.json')if (RECORD/'git-status.json').exists()else {}
            done=set(expected())-set(state['awaiting_verification'])if state else set()
            if len(r)>len(done) or state.get('scope')!='drawer and sorting data only':send(r)
            if len(r)==len(expected()):
                print('DONE',len(r),flush=True)
                return
        except Exception as exc:
            print('RETRY',type(exc).__name__,str(exc)[:100],flush=True)
        time.sleep(120)
    raise TimeoutError('Remaining groups: '+str(sorted(set(expected())-set(received()))))
if __name__=='__main__':main()
