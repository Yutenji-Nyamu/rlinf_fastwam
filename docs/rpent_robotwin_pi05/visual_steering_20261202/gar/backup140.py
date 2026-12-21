"""Back up only the unguided drawer action expert. Existing Sidney archive, append-only."""
from tempfile import TemporaryDirectory
from pathlib import Path
import hashlib, json, os, time
import requests, torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B,HUB,OWNER,place,write,digest
from publish_cabinet_slot1 import REPO,read
from gar_ae124 import EXPERT

SUB='experts/put_object_cabinet/gar117-raw-50000'
base_sha='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
weight='actor/model_state_dict/full_weights.pt'
url=f'{HUB}/models/{REPO}'
http=requests.Session()
http.trust_env=False

def listing():
    r=http.get(f'{HUB}/api/v1/models/{REPO}/repo/files',
               params=dict(Revision='master',Recursive='true'),timeout=60)
    r.raise_for_status()
    return {x['Path']:x for x in r.json()['Data']['Files']}

def main():
    assert ModelScopeConfig.get_user_info()[0]==OWNER
    api=HubApi(endpoint=HUB)
    folder=B/'size-ranking-1207/cabinet-priority/gar117'
    src=B.parents[1]/'models/cabinet-clean-192/gar117-raw/checkpoints/global_step_50000'
    info=read(src/'size_policy.json')
    assert info['step']==50000 and info['gar_guided']==False and info['gar_parent'] is None
    assert read(src/'size_complete.json')['stage']=='gar117-raw'
    payload=torch.load(src/weight,weights_only=True,map_location='cpu',mmap=True)
    assert set(payload)=={'keys','expert','frozen_sha256','gar_format','step'}
    assert payload['step']==50000 and payload['gar_format']=='gar-ae-125'
    assert len(payload['keys'])==813 and len(payload['expert'])==209
    assert all(k.startswith(EXPERT) and isinstance(t,torch.Tensor) for k,t in payload['expert'].items())
    assert sum(v.numel() for v in payload['expert'].values())==693422112
    report=next(read(p) for p in (folder/'raw-selection').glob('*.json') if p.name.startswith('gar117-ae-50000'))
    assert report['success']==184 and report['n']==192 and report['calls']==1183
    assert sorted(report['failed'])==[105,456,1323,1471,1681,1692,1805,1895]
    assert Path(report['checkpoint']).resolve()==src.resolve()
    remote=listing()
    assert remote['model.safetensors']['Sha256']==base_sha
    with TemporaryDirectory(dir=folder) as temp:
        dest=Path(temp)/SUB
        place(src/weight,dest/weight)
        write(dest/'size_policy.json',dict(info,base_model='native',trained_from='native'))
        write(dest/'evaluation.json',dict(task='put_object_cabinet',horizon=50,denoise=10,limit=700,
             width=16,success=184,n=192,calls=1183,failed=sorted(report['failed']),
             frozen_sha256=payload['frozen_sha256'],base_sha256=base_sha,weight_sha256=digest(dest/weight)))
        (dest/'README.md').write_text("""# RoboTwin put_object_cabinet · single-task action expert

The selected first-stage student and teacher for subsequent GAR experiments. 50 official demonstrations, 50,000 updates, 693,422,112 trainable parameters. No soft prompts or action guidance. Trained from the SidneyXie multitask base archived at the root. The fixed 192 training-origin episodes are development evaluations.

The .pt file stores the 209 trainable tensors only. Keep this directory structure and change native in size_policy.json to your absolute local RLinf-native Sidney conversion directory (original revision e49e2ab6c11f07511573b67261bd129e88d0a416). Use gar_checkpoint125.load_weights on actor/model_state_dict/full_weights.pt. It restores the 604 frozen tensors and verifies the frozen fingerprint. Optimizer state excluded.

[Loader and dependencies](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202) · [Protocol](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/61_eval_time.md)
""")
        files={x.relative_to(temp).as_posix():dict(bytes=x.stat().st_size,sha256=digest(x)) for x in dest.rglob('*') if x.is_file()}
        assert len(files)==4
        print('ready',files,flush=True)
        for f,v in files.items():
            if f in remote and remote[f].get('Sha256'):
                assert remote[f]['Sha256']==v['sha256']
        if not files.keys()<=remote.keys():
            api.upload_folder(repo_id=REPO,repo_type='model',folder_path=temp,max_workers=2,
                              commit_message='Archive the single-task 50k drawer action expert and 184/192 selection')
        for i in range(8):
            remote=listing()
            if files.keys()<=remote.keys(): break
            time.sleep(3)
        for f,v in files.items():
            assert remote[f]['Size']==v['bytes']
            h=hashlib.sha256()
            with http.get(url+'/resolve/master/'+f,stream=True,timeout=120) as r:
                r.raise_for_status()
                for chunk in r.iter_content(8<<20): h.update(chunk)
            assert h.hexdigest()==v['sha256'], f
            print('readback',f,flush=True)
        print('receipt140',json.dumps(dict(path=SUB,repo=REPO,verified=files)),flush=True)

if __name__=='__main__': main()
