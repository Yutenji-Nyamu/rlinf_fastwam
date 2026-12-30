"""Publish two immutable GAR releases to separate folders of the original public dataset."""
from msplus187 import HERE, REPO, OUT, PREFIX, stamp, digest, data, read, VOLUMES, AUX, put, PREV
from pathlib import Path
from modelscope.hub.api import HubApi,ModelScopeConfig
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,sys,os,fcntl,time,requests
HOST='https://www.modelscope.cn'
def log(*x):print(time.strftime('%T'),*x,flush=True)
def verify(k,v):
    with requests.Session()as s:
        s.trust_env=False
        with s.get(HOST+'/datasets/'+REPO+'/resolve/master/'+k,stream=True,timeout=(20,110))as r:
            r.raise_for_status()
            h=hashlib.sha256();size=0
            for b in r.iter_content(4<<20):h.update(b);size+=len(b)
            assert dict(bytes=size,sha256=h.hexdigest())==v,k
def tree(api,prefix):
    recs=api.get_dataset_files(repo_id=REPO,root_path=prefix,recursive=True,page_size=100)
    assert len(recs)<100
    return {r['Path'].strip('/')[len(prefix):]:dict(bytes=int(r['Size']),sha256=r['Sha256'])for r in recs if r['Path'].strip('/').startswith(prefix)}
def retry(f,*args):
    for i in range(7):
        try:return f(*args)
        except AssertionError:raise
        except Exception as exc:
            log(f.__name__,'retry',i,type(exc).__name__)
            if i==6:raise RuntimeError(f.__name__)from None
            time.sleep(3+3*i)
def main(kind,seal):
    assert __debug__ and REPO=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    assert kind in ('msplus187','repro186')
    guard=(HERE/(kind+'.lock')).open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if kind=='msplus187':
        assert seal=='f4d30d04127c7a3afa8d39a07960c3a742a1e896e43cc4d6d6bef97b0eb63234'
        prefix=PREFIX;folder=OUT;finish=['delta187.json','README.md']
        names=VOLUMES+AUX+finish
    else:
        prefix='evaluation/xgar186-50k/'
        folder=HERE/'repro186';finish=['inventory.json','README.md']
        names=['runtime.zip','train50.zip','follow.zip']+[f'{mode}-{t}.zip'for mode in ('autonomous','reactive')for t in range(5)]+finish
    doc=HERE/(kind+'_sealed.json')
    assert digest(doc)==seal
    m=read(doc)
    assert m['repo']==REPO and m['prefix']==prefix
    expected={k:{p:v[p]for p in ('bytes','sha256')} for k,v in m['files'].items()}
    assert sorted(names)==sorted(expected)
    for k in names:
        p=folder/k
        assert p.is_file() and p.resolve()==p and p.stat().st_uid==os.getuid() and stamp(p)==expected[k]
    api=HubApi(endpoint=HOST)
    prev=retry(tree,api,'gar/186-recovery/')
    assert prev['delta186.json']['sha256']=='a3acb6469ad6b95956d8f061f7db071400d551e4355893dd93341629d97d385e'
    def upload(group):
        found=tree(api,prefix)
        assert all(k in expected and expected[k]==v for k,v in found.items()),'remote differs'
        missing=[k for k in group if k not in found]
        if missing:
            paths=[str(folder/k)for k in missing]
            assert set(api._prepare_upload_folder(paths,prefix,allow_patterns=missing))=={(prefix+k,str(folder/k))for k in missing}
            log('sending',prefix,missing)
            api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=paths,path_in_repo=prefix,
                 allow_patterns=missing,revision='master',max_workers=8,commit_message=kind+' '+('description and inventory'if group==finish else 'verified GAR assets'))
        found=tree(api,prefix)
        if any(k not in found for k in group):raise RuntimeError('tree refreshing')
        assert all(found[k]==expected[k]for k in group)
        log('matched',len(found))
    retry(upload,names[:-2]);retry(upload,finish)
    assert retry(tree,api,prefix)==expected
    base=dict(prefix=prefix,repo=REPO,seal=seal)
    for k in finish:retry(verify,prefix+k,expected[k])
    put(HERE/(kind+'_tree.json'),data(dict(base,files=expected,anonymous=finish)))
    log('tree verified and docs read back')
    file=HERE/(kind+'_checked.json')
    seen=read(file)['files']if file.exists()else {}
    assert all(expected[k]==v for k,v in seen.items())
    seen.update({k:expected[k]for k in finish})
    with ThreadPoolExecutor(max_workers=7)as pool:
        jobs={pool.submit(retry,verify,prefix+k,expected[k]):k for k in names if k not in seen}
        for job in as_completed(jobs):
            job.result();k=jobs[job];seen[k]=expected[k]
            tmp=file.with_suffix('.part')
            tmp.write_bytes(data(dict(base,files=seen)));tmp.replace(file)
            log('read',k,len(seen))
    assert seen==expected
    log('verified',len(seen),sum(r['bytes']for r in seen.values()))
if __name__=='__main__':main(*sys.argv[1:])
