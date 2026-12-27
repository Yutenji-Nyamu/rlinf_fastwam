"""Append a standalone inference expert to the same robot model repository as its parent."""
import re,os,json,hashlib,requests,time,sys,torch
from pathlib import Path
from modelscope_archive import B, HUB, OWNER, digest, write, place
from modelscope.hub.api import HubApi, ModelScopeConfig
from publish_cabinet_slot1 import REPO
from gar_ae124 import EXPERT
here=Path(__file__).resolve().parent
assert __debug__ and OWNER=='yutenjiNyamu' and REPO==OWNER+'/SidneyXie-pi05_robotwin-backup'
assert ModelScopeConfig.get_user_info()[0]==OWNER
api=HubApi(endpoint=HUB)
http=requests.Session();http.trust_env=False
weight='actor/model_state_dict/full_weights.pt'
root='experts/multitask/'
sub=root+'gar182-h160-100000'
parent="native"
base_sha='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
stage=Path('/data2')/Path.home().name/'gar182-mid-model'
out=stage/sub
out.mkdir(exist_ok=True,parents=True)
assert out.resolve()==out
jobs=B.parents[1]/'models/cabinet-clean-192'
job=jobs/'gar182-five'
src=jobs.parent/'protected-eval/gar182-five-mid-20261227/global_step_100000'
read=lambda p:json.loads(p.read_bytes())
def listing():
    r=http.get(f'{HUB}/api/v1/models/{REPO}/repo/files',params=dict(Revision='master',Recursive='true'),timeout=60)
    r.raise_for_status()
    return {x['Path']:x for x in r.json()['Data']['Files']}
current=listing()
assert current['model.safetensors']['Sha256']==base_sha
info=read(src/'size_policy.json')
assert info['gar_parent']==info['base_model'] and Path(info['base_model']).name=='sidney-pi05-robotwin-e49e2ab'
assert info['base_model']==info['trained_from'] and info['step']==100000 and info['gar_guided']
d=torch.load(src/weight,weights_only=True,mmap=True,map_location='cpu')
assert d['gar_format']=='gar-ae-125' and d['step']==100000 and len(d['keys'])==814
assert len(d['expert'])==210 and all(k.startswith(EXPERT) and torch.is_tensor(t) for k,t in d['expert'].items())
assert sum(t.numel()for t in d['expert'].values())==693436448 and d['expert']['gar_mask_proj.weight'].numel()==14336
assert set(d)=={'keys','expert','gar_format','step','frozen_sha256'}
if not (out/weight).is_file():
    import shutil
    (out/weight).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/weight,out/weight)
sha=digest(out/weight)
assert sha==digest(src/weight)
recipe=read(job/'recipe.json')
write(out/'size_policy.json',dict(info,base_model='native',trained_from='native',gar_parent=parent))
write(out/'recipe.json',dict(recipe,parent=parent))
assert sha=='f083c088545ea5e4d5a345b49a983e15b9c70c68a46cf6007540c885d7714065'
assert recipe['batch']==32 and recipe['optimizer']['total_training_steps']==200000
scores=read(here/'runcheck182.json')
write(out/'evaluation.json',dict(horizon=160,step=100000,denoise=1,styles=['normal'],cfg=1,seeds_per_task=48,
    panel=scores['panel'],follow=scores['mid_follow'],base_sha256=base_sha,frozen_sha256=d['frozen_sha256'],weight_sha256=sha,
    dataset='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221',evaluation='evaluation/gar182-100k',pool='evaluation/gar182-100k/hub182_pool.json'))
(out/'README.md').write_text("""# GAR 182 · five tasks · 100k midpoint

Frozen native pi0.5 backbone, 160 actions per proposal, one denoising step and a shared action expert. The five tasks are put_object_cabinet, handover_block, place_can_basket, place_cans_plasticbox and scan_object. The complete training budget is 200,000 updates. This archive preserves the measured 100,000-update snapshot. The panel has 48 fixed initial scenes per task. At normal style and CFG 1 the native comparison, autonomous and reactive policies solve 166, 204 and 213 out of 240. The panel contains 175 scenes outside the training pool.

Reconstruct the native directory from the repository model.safetensors at the SHA-256 in evaluation.json using the Sidney e49e2ab RLinf conversion. Set base_model, trained_from and gar_parent in size_policy.json to that directory. Load the 210 action-expert tensors with the GAR loader, including gar_mask_proj. Set the horizon to 160. The public model is for inference. The optimizer shards are retained separately by the project.

[Project sources and archived configuration](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar182-five-h160-100k-20261227) · [Benchmark and training pool](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar182-100k)
""")
files={x.relative_to(stage).as_posix():dict(bytes=x.stat().st_size,sha256=digest(x)) for x in stage.rglob('*') if x.is_file()}
assert set(files)=={sub+'/'+k for k in (weight,'size_policy.json','README.md','evaluation.json','recipe.json')}
for n in files:
    assert not (stage/n).is_symlink()
    if not n.endswith('.pt'):
        content=(stage/n).read_bytes()
        assert os.fsencode(Path.home().name) not in content
        assert not re.search(rb'(/(?:data2?|home)/|pass(?:word|phrase)|token=|ssh-)',content,re.I)
record=dict(repo=REPO,path=sub,files=files,base=base_sha,weight=sha,parent=base_sha,frozen_sha256=d['frozen_sha256'])
write(here/'model-pre182.json',record)
print("validated",len(files),sha)
if sys.argv[1]=='check':sys.exit()
def verify(n):
    for attempt in range(4):
        try:
            h=hashlib.sha256()
            with http.get(f'{HUB}/models/{REPO}/resolve/master/'+n,stream=True,timeout=120) as r:
                r.raise_for_status()
                for b in r.iter_content(4<<20):h.update(b)
            assert h.hexdigest()==files[n]['sha256']
            print('verified',n)
            return
        except Exception as e:
            if attempt==3:raise RuntimeError(type(e).__name__+' '+n) from None
            time.sleep(5+attempt*3)
for n in files.keys()&current.keys():verify(n)
if not files.keys()<=current.keys():
    api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=2,commit_message='Archive GAR 182 H160 five-task 100k midpoint and model lineage')
for i in range(12):
    post=listing()
    if files.keys()<=post.keys():break
    time.sleep(4)
assert all(post[n]['Size']==v['bytes']for n,v in files.items()) and post[sub+'/'+weight]['Sha256']==sha
write(here/'model-published182.json',record)
for n in files.keys()-current.keys():verify(n)
write(here/'model-verified182.json',dict(record,verified=len(files)))
print('done',len(files))
