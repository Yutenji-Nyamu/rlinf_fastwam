"""Publish the two sealed references once the server-side file digests match.
The long-running full-reader uses the same fixed hashes and checks for existing paths
before any upload. Only the digest receipt is written here; its receipt is independent.
"""
import fcntl,os,sys,time
from modelscope.hub.api import HubApi,ModelScopeConfig
from msplus186 import HERE,REPO,PREFIX,OUT,digest,stamp,data,read,put,VOLUMES,AUX
from msplus186_publish import SEAL,HOST,verify,log
FINAL=['delta186.json','README.md']
def tree(api):
    records=api.get_dataset_files(repo_id=REPO,root_path=PREFIX,recursive=True,page_size=100)
    assert all(r['Path'].strip('/').startswith(PREFIX)for r in records)and len(records)<100
    found={r['Path'].strip('/')[len(PREFIX):]:dict(bytes=int(r['Size']),sha256=r['Sha256'])for r in records}
    assert len(found)==len(records)
    return found
def run():
    assert __debug__ and sys.argv[1:]==['--complete-public-index']and not os.getenv('CUDA_VISIBLE_DEVICES')
    assert REPO=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221' and PREFIX=='gar/186-recovery/'
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    lock=(HERE/'msplus186-index.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=HERE/'msplus186_sealed.json'
    assert digest(path)==SEAL
    meta=read(path)
    assert meta['repo']==REPO and meta['prefix']==PREFIX
    expected={k:dict(bytes=v['bytes'],sha256=v['sha256'])for k,v in meta['files'].items()}
    assert set(expected)==set(VOLUMES+AUX+FINAL)
    api=HubApi(endpoint=HOST)
    found=tree(api)
    assert set(VOLUMES+AUX)<=set(found)<=set(expected)
    assert all(expected[k]==v for k,v in found.items())
    log('tree matched',len(found),sum(v['bytes']for v in found.values()))
    missing=[k for k in FINAL if k not in found]
    if missing:
        for k in missing:
            f=OUT/k
            assert f.resolve()==f and f.is_file() and f.stat().st_uid==os.getuid()and stamp(f)==expected[k]
        # Never overlap the final commit phase of an existing full-reader.
        assert len(read(HERE/'msplus186_verified.json').get('files',{}))<15 if (HERE/'msplus186_verified.json').exists()else True
        assert tree(api)==found
        targets=[str(OUT/k)for k in missing]
        assert set(api._prepare_upload_folder(targets,PREFIX,allow_patterns=missing))=={(PREFIX+k,str(OUT/k))for k in missing}
        api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=targets,path_in_repo=PREFIX,
                          allow_patterns=missing,revision='master',max_workers=2,
                          commit_message='X186 restore index and training pool description')
    for _ in range(8):
        found=tree(api)
        if found==expected:break
        time.sleep(2)
    assert found==expected
    anon={k:verify(k,expected[k])for k in FINAL}
    put(HERE/'msplus186_tree.json',data(dict(repo=REPO,prefix=PREFIX,seal=SEAL,method='get_dataset_files',
        fields=['Size','Sha256'],files=found,anonymous_documents=anon)))
    log('complete',len(found),sum(r['bytes']for r in found.values()))
if __name__=='__main__':run()
