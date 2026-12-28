"""Publish five reviewed, pinned artifacts to the same project as the verified 100k model."""
from pathlib import Path
import hashlib, json, os, sys, time
import requests
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import HUB
from protect import checksum

def publish():
    here=Path(__file__).resolve().parent
    path=here/'winner-files.json'
    assert __debug__ and path.resolve()==path
    assert checksum(path)=='11c3167981f1edb04ba868094ff00db83841ad0ea15362144fc499c41eb08b9e'
    manifest=json.loads(path.read_bytes())
    previous=json.loads((here.parent/'midarchive182/model-verified182.json').read_bytes())
    assert previous['verified']==5 and previous['repo']==manifest['repo']=='yutenjiNyamu/SidneyXie-pi05_robotwin-backup'
    assert previous['base']==manifest['base'] and previous['path']=='experts/multitask/gar182-h160-100000'
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    assert HUB in ['https://www.modelscope.cn','https://modelscope.cn']
    api=HubApi(endpoint=HUB)
    http=requests.Session()
    http.trust_env=False
    prefix='experts/multitask/gar182-h160-180000/'
    stage=Path('/data2')/Path.home().name/'gar182-winner-model'
    repo=manifest['repo']
    keys=[prefix+x for x in ('actor/model_state_dict/full_weights.pt','size_policy.json','recipe.json','evaluation.json','README.md')]
    assert set(keys)==set(manifest['files'])
    def listing():
        r=http.get(f'{HUB}/api/v1/models/{repo}/repo/files',params=dict(Revision='master',Recursive='true'),timeout=60)
        r.raise_for_status()
        return {x['Path']:x for x in r.json()['Data']['Files']}
    index=listing()
    assert index['model.safetensors']['Sha256']==manifest['base']
    for name in keys:
        f=stage/name
        info=manifest['files'][name]
        assert f.resolve()==f and f.is_file() and f.stat().st_uid==os.getuid()
        assert f.stat().st_size==info['bytes'] and checksum(f)==info['sha256']
        if name not in index:
            api.upload_file(repo_id=repo,repo_type='model',path_or_fileobj=str(f),path_in_repo=name,commit_message='GAR 182 five tasks 180000 '+f.name)
        for attempt in range(6):
            try:
                h=hashlib.sha256()
                with http.get(f'{HUB}/models/{repo}/resolve/master/'+name,stream=True,timeout=135)as response:
                    response.raise_for_status()
                    for b in response.iter_content(8<<20):h.update(b)
                assert h.hexdigest()==info['sha256']
                break
            except Exception as exc:
                if attempt==5:raise RuntimeError(type(exc).__name__+' '+name)from None
                time.sleep(5+attempt*4)
        print('verified',name,flush=True)
    published=listing()
    assert all(published[n]['Size']==manifest['files'][n]['bytes']for n in keys)
    assert published[keys[0]]['Sha256']==manifest['weight']
    (here/'winner-verified.json').write_text(json.dumps(dict(manifest,verified=5),indent=2)+'\n')
    print('verified 5/5',flush=True)
if __name__=='__main__':
    if sys.argv[1:]!=['--publish-pinned-180000']:raise SystemExit('explicit artifact set required')
    publish()
