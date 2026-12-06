"""Prepare, publish and verify the reviewed expert split in the user's ModelScope dataset."""
import argparse,fcntl,getpass,hashlib,json,os,sys
from pathlib import Path

REPO='yutenjiNyamu/RoboTwin50-Visual-Language-Steering'
def prepare(source,stage,license_path):
    doc=(source/'README.md').read_text()
    doc=doc.replace('The collected split contains individually reviewed natural successes and successful recoveries. Counts and episode lengths are in `index.json`.','This release contains the reviewed expert split. Episode lengths are in the annotation manifest.')
    start=doc.index('## Read a collected example');end=doc.index('A circle indicates',start);doc=doc[:start]+doc[end:]
    idx=json.loads((source/'index.json').read_bytes())
    allfiles={}
    for entry in idx['files']:
        rel=entry['path']
        if not rel.startswith('expert/'):continue
        src=source/rel;dst=stage/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():os.link(src,dst)
        assert src.samefile(dst) and src.stat().st_size==entry['bytes'];allfiles[rel]=entry['bytes']
    assert len(allfiles)==52 and idx['expert_episodes']==2500 and idx['expert_frames']==549787
    (stage/'README.md').write_text(doc)
    (stage/'index.json').write_text(json.dumps(dict(expert_tasks=50,expert_episodes=idx['expert_episodes'],
        expert_frames=idx['expert_frames'],files=allfiles),indent=2)+'\n')
    license_bytes=license_path.read_bytes()
    assert b'MIT License' in license_bytes and b'Tianxing Chen' in license_bytes
    (stage/'LICENSE').write_bytes(license_bytes)
    expected=set(allfiles)|{'README.md','index.json','LICENSE'}
    assert {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}==expected
    return dict(files=len(expected),bytes=sum((stage/s).stat().st_size for s in expected),episodes=2500,sha256_index=hashlib.sha256((stage/'index.json').read_bytes()).hexdigest())

def publish(stage,detach=False):
    import requests
    from modelscope.hub.api import HubApi,ModelScopeConfig
    os.umask(0o077)
    lock=(stage.parent/'expert-modelscope-upload.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('A dataset upload is already running.');return
    api=HubApi(endpoint='https://www.modelscope.cn')
    token=None;identity=ModelScopeConfig.get_user_info()
    if not (identity and identity[0]==REPO.split('/')[0] and api.get_cookies(cookies_required=False)):
        token=getpass.getpass('ModelScope SDK write token for yutenjiNyamu (hidden): ').strip()
        if not token:raise SystemExit('A write token is required.')
        api.login(access_token=token)
        identity=ModelScopeConfig.get_user_info()
    if not identity or identity[0]!=REPO.split('/')[0]:raise SystemExit('Account differs from the dataset owner.')
    if detach:
        sys.stdout.flush();sys.stderr.flush()
        child=os.fork()
        if child:
            print(f'Authorized. Upload is running on SZ1 (PID {child}). You can close this terminal.',flush=True);return
        os.setsid()
        with open(os.devnull,'rb') as source,(stage.parent/'expert-modelscope-upload.log').open('ab') as output:
            os.dup2(source.fileno(),0);os.dup2(output.fileno(),1);os.dup2(output.fileno(),2)
    api.create_repo(REPO,repo_type='dataset',visibility='public',license='MIT',token=token,exist_ok=True)
    api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(stage),token=token,max_workers=4,
                      commit_message='Publish 2,500 reviewed demonstrations with all three camera streams')
    # Query the public tree with a fresh unauthenticated client.
    public=requests.Session(); found={}
    endpoint='https://www.modelscope.cn/api/v1/datasets/'
    meta=public.get(endpoint+REPO,timeout=30);meta.raise_for_status()
    dataset_id=meta.json()['Data']['Id']
    for page in range(1,5):
        result=public.get(endpoint+str(dataset_id)+'/repo/tree',params={'Root':'/','Revision':'master','Recursive':'True','PageNumber':page,'PageSize':100},timeout=35)
        result.raise_for_status();body=result.json()
        rows=body['Data']['Files']
        for row in rows:
            if row.get('Type') not in ('tree','dir'):found[row['Path'].strip('/')]=int(row.get('Size') or 0)
        if len(rows)<100:break
    expected={p.relative_to(stage).as_posix():p.stat().st_size for p in stage.rglob('*') if p.is_file()}
    mismatch=[name for name,n in expected.items() if found.get(name)!=n]
    if mismatch:raise RuntimeError(f'Public file verification pending for {len(mismatch)} paths. First: {mismatch[0]}')
    receipt={'url':'https://www.modelscope.cn/datasets/'+REPO,'public_verified_files':len(expected),'bytes':sum(expected.values())}
    (stage.parent/'modelscope-expert-publication.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',type=Path);p.add_argument('--prepare-from',type=Path);p.add_argument('--license',type=Path);p.add_argument('--publish',action='store_true');p.add_argument('--detach',action='store_true');a=p.parse_args()
    if a.prepare_from:print(json.dumps(prepare(a.prepare_from,a.stage,a.license)),flush=True)
    if a.publish:publish(a.stage,a.detach)
