"""Additional exact launch scripts plus the public offline verifier, no change to either parent."""
from publish187 import verify,tree,HOST,retry,log,HubApi,ModelScopeConfig
from msplus187 import data,read,put,REPO,HERE,stamp,digest
import json,zipfile,hashlib,sys
path=HERE/'initial'
prefix='evaluation/xgar186-50k-start/'
base=HERE/'repro186'
files=['eval185.py','evalplus186.py','check186.py','map.json','README.md']
def prepare():
    assert read(HERE/'repro186_checked.json')['seal']=='470bbcf452549aa73e6e23d87a1311fc10673bc71ecdc0f891cb59f932381032'
    with zipfile.ZipFile(base/'train50.zip')as z,zipfile.ZipFile(base/'runtime.zip')as r:
        original=json.loads(z.read('sources-run.json'))
        used=json.loads(r.read('original-digests.json'))
        slots=read(path/'map.json')
        assert len(original)==len(slots)==35
        for k,v in original.items():
            s=slots[k]
            assert s['sha256']==v
            if k in files[:2]:
                assert s['path']=='initial/'+k and digest(path/k)==v
            else:assert used[s['path']]==v
    put(path/'README.md',(HERE/'initial186.md').read_bytes())
    put(path/'check186.py',(HERE/'check186.py').read_bytes())
    for name in files[:3]:compile((path/name).read_bytes(),name,'exec')
    expected={k:stamp(path/k)for k in files}
    obj=dict(repo=REPO,prefix=prefix,files=expected)
    seal=HERE/'init186_sealed.json'
    put(seal,data(obj))
    print('initial35',digest(seal))
    return obj,digest(seal)
def publish(key):
    obj,seal=prepare()
    assert key==seal
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    api=HubApi(endpoint=HOST)
    def update():
        existing=tree(api,prefix)
        assert all(obj['files'][k]==v for k,v in existing.items())
        need=[k for k in files if k not in existing]
        if need:
            items=[str(path/k)for k in need]
            assert set(api._prepare_upload_folder(items,prefix,allow_patterns=need))=={(prefix+k,str(path/k)) for k in need}
            api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=items,path_in_repo=prefix,
                      allow_patterns=need,revision='master',max_workers=3,commit_message='X186 initial evaluation sources and offline archive verification')
        if tree(api,prefix)!=obj['files']:raise RuntimeError('tree refresh')
    retry(update)
    for k,v in obj['files'].items():retry(verify,prefix+k,v)
    put(HERE/'init186_checked.json',data(dict(obj,seal=key)))
    print('matched 35 launch hashes, verified public supplement',len(files))
if __name__=='__main__':
    if len(sys.argv)==1:prepare()
    else:publish(sys.argv[1])
