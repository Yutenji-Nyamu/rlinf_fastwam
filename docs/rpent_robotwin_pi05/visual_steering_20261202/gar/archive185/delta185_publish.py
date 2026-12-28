"""Publish the exact sealed files to the existing GAR dataset, then verify anonymously."""
from delta185 import HERE, OUT, REPO, PREFIX, BASE_INDEX, digest, read, stamp, data
from concurrent.futures import ThreadPoolExecutor
from modelscope.hub.api import HubApi, ModelScopeConfig
import requests,hashlib,time,fcntl,os,sys
SEAL='a713f6b9b6c846141b238423dfa426cd4a704a2760259797fb363c6cb9f7ee77'
HOST='https://www.modelscope.cn'
RECEIPT=HERE/'delta185-verified.json'
def verify(k,d):
    url=HOST+'/datasets/'+REPO+'/resolve/master/'+PREFIX+k
    for i in range(10):
        try:
            with requests.Session() as s:
                s.trust_env=False
                with s.get(url,stream=True,timeout=(30,150)) as r:
                    r.raise_for_status()
                    sha=hashlib.sha256()
                    n=0
                    for b in r.iter_content(4<<20):
                        sha.update(b)
                        n+=len(b)
                    assert n==d['bytes'] and sha.hexdigest()==d['sha256']
                    return
        except Exception as x:
            print(time.strftime('%T'),'verify retry',k,type(x).__name__,flush=True)
            if i==9:raise RuntimeError(k) from None
            time.sleep(6+i*5)
def list_files(api):
    known=set()
    for i in range(1,51):
        page=api.get_dataset_files(repo_id=REPO,page_number=i,page_size=100)
        known.update(r['Path'].strip('/')for r in page)
        if len(page)<100:return known
    raise RuntimeError('truncated listing')
def main():
    assert __debug__ and sys.argv[1:]==['--publish-86']
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu' and not os.getenv('CUDA_VISIBLE_DEVICES')
    assert REPO=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221' and PREFIX=='gar/185-recovery/'
    lock=(HERE/'delta185-upload.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seal=HERE/'delta185-sealed.json'
    assert digest(seal)==SEAL
    files=read(seal)['files']
    pieces=[f'recovery-{i:02d}.zip'for i in range(8)]+['draws64.npy','draws64.json']
    final=['delta185.json','README.md']
    assert set(files)==set(pieces+final)
    receipt=read(RECEIPT) if RECEIPT.exists() else dict(repo=REPO,prefix=PREFIX,seal=SEAL,files={})
    assert receipt['repo']==REPO and receipt['prefix']==PREFIX and receipt['seal']==SEAL
    api=HubApi(endpoint=HOST)
    known=list_files(api)
    assert BASE_INDEX in known
    def push(k):
        nonlocal known
        p=OUT/k
        d={key:files[k][key]for key in ['bytes','sha256']}
        assert p.resolve()==p and p.is_file() and p.stat().st_uid==os.getuid() and stamp(p)==d
        if k in receipt['files']:
            assert receipt['files'][k]==dict(d,anonymous=True) and PREFIX+k in known
            return
        for i in range(8):
            try:
                if i:known=list_files(api)
                if PREFIX+k not in known:
                    api.upload_file(repo_id=REPO,repo_type='dataset',path_or_fileobj=str(p),path_in_repo=PREFIX+k,
                        commit_message='GAR 185 recovery increment '+k)
                print(time.strftime('%T'),'on hub',k,flush=True)
                return d
            except Exception as exc:
                print(time.strftime('%T'),'retry',k,type(exc).__name__,flush=True)
                if i==7:raise RuntimeError(k) from None
                time.sleep(5+8*i)
    def drain(block=False):
        for k,(d,f) in list(waiting.items()):
            if not block and not f.done():continue
            f.result()
            receipt['files'][k]=dict(d,anonymous=True)
            tmp=RECEIPT.with_suffix('.tmp')
            tmp.write_bytes(data(receipt))
            tmp.replace(RECEIPT)
            waiting.pop(k)
            print(time.strftime('%T'),'verified',k,len(receipt['files']),flush=True)
    waiting={}
    with ThreadPoolExecutor(max_workers=3)as pool:
        for group in [pieces,final]:
            for k in group:
                d=push(k)
                if d:waiting[k]=d,pool.submit(verify,k,d)
                drain()
            drain(True)
    print('complete',len(receipt['files']),flush=True)
if __name__=='__main__':main()
