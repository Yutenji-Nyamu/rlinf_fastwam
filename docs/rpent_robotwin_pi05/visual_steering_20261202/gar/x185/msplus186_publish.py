"""Approved, fixed 20-file X186 increment only. No directory scan or model upload."""
import os,time,sys,fcntl,hashlib,requests
from concurrent.futures import ThreadPoolExecutor,as_completed
from msplus186 import HERE,OUT,REPO,PREFIX,BASE,PREV,VOLUMES,AUX,read,data,stamp,digest
from modelscope.hub.api import HubApi,ModelScopeConfig
HOST='https://www.modelscope.cn'
SEAL='3c17881003f76e1dde52d217c6fed49e10c63f5a45a750b7391d09e0e90fc996'
MARK=HERE/'msplus186_verified.json'
def log(*args):print(time.strftime('%T'),*args,flush=True)
def known(api):
    files=set()
    for i in range(1,51):
        rows=api.get_dataset_files(repo_id=REPO,page_number=i,page_size=100)
        files.update(r['Path'].strip('/')for r in rows)
        if len(rows)<100:
            assert BASE in files and PREV in files
            return {x[len(PREFIX):] for x in files if x.startswith(PREFIX)}
    raise RuntimeError('incomplete listing')
def verify(k,d):
    url=HOST+'/datasets/'+REPO+'/resolve/master/'+PREFIX+k
    for i in range(8):
        try:
            with requests.Session()as s:
                s.trust_env=False
                with s.get(url,stream=True,timeout=(18,100))as r:
                    r.raise_for_status()
                    count=0;h=hashlib.sha256()
                    for chunk in r.iter_content(4<<20):
                        count+=len(chunk);h.update(chunk)
                    if count==d['bytes']and h.hexdigest()==d['sha256']:
                        return dict(bytes=count,sha256=h.hexdigest(),anonymous=True)
                    raise ValueError('unexpected content')
        except Exception as exc:
            log('readback retry',k,type(exc).__name__)
            if i==7:raise RuntimeError(k)from None
            time.sleep(4+4*i)
def main():
    assert __debug__ and sys.argv[1:]==['--publish-sealed-124'] and not os.getenv('CUDA_VISIBLE_DEVICES')
    assert REPO=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221' and PREFIX=='gar/186-recovery/'
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    lock=(HERE/'msplus186-publish.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sealed=HERE/'msplus186_sealed.json'
    assert digest(sealed)==SEAL
    manifest=read(sealed)
    assert manifest['repo']==REPO and manifest['prefix']==PREFIX
    files=manifest['files']
    pieces=VOLUMES+AUX;final=['delta186.json','README.md']
    assert set(pieces+final)==set(files)and len(files)==20
    assert sum(d['bytes']for d in files.values())==7856029118
    def entry(k):return {t:files[k][t] for t in ('sha256','bytes')}
    for k in files:
        p=OUT/k
        assert p.resolve()==p and p.is_file()and p.stat().st_uid==os.getuid() and stamp(p)==entry(k)
    report=read(MARK)if MARK.exists()else dict(repo=REPO,prefix=PREFIX,seal=SEAL,files={})
    assert (report['repo'],report['prefix'],report['seal'])==(REPO,PREFIX,SEAL)
    api=HubApi(endpoint=HOST)
    for group in (pieces,final):
        for i in range(6):
            try:
                existing=known(api)
                assert existing<=set(files)
                missing=[k for k in group if k not in existing]
                for k in group:
                    if k in report['files']:
                        assert k in existing and report['files'][k]==dict(entry(k),anonymous=True)
                if missing:
                    paths=[str(OUT/k)for k in missing]
                    expected={(PREFIX+k,str(OUT/k)) for k in missing}
                    assert set(api._prepare_upload_folder(paths,PREFIX,allow_patterns=missing))==expected
                    log('publishing',missing)
                    # The SDK receives only the sealed regular file names, uploads in parallel and commits once.
                    api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=paths,path_in_repo=PREFIX,
                        allow_patterns=missing,revision='master',max_workers=8 if i==0 else 4,
                        commit_message='X186 124 stable recovery demonstrations' if group is pieces else 'X186 restore index and training pool description')
                break
            except AssertionError:raise
            except Exception as exc:
                log('publish retry',i,type(exc).__name__)
                if i==5:raise RuntimeError('upload')from None
                time.sleep(3+4*i)
        with ThreadPoolExecutor(max_workers=7)as pool:
            jobs={pool.submit(verify,k,entry(k)):k for k in group if k not in report['files']}
            for future in as_completed(jobs):
                k=jobs[future]
                report['files'][k]=future.result()
                tmp=MARK.with_suffix('.tmp');tmp.write_bytes(data(report));tmp.replace(MARK)
                log('verified',k,len(report['files']))
    assert set(report['files'])==set(files)==known(api)
    assert all(report['files'][k]==dict(entry(k),anonymous=True) for k in files)
    log('complete',len(report['files']),sum(z['bytes']for z in report['files'].values()))
if __name__=='__main__':main()
