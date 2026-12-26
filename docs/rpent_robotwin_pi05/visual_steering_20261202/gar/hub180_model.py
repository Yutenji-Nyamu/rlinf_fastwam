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
root='experts/put_object_cabinet/'
sub=root+'gar174-h100-90000'
parent="native"
base_sha='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
stage=Path('/data2')/Path.home().name/'gar180-model'
out=stage/sub
out.mkdir(exist_ok=True,parents=True)
assert out.resolve()==out
jobs=B.parents[1]/'models/cabinet-clean-192'
job=jobs/'gar174-one'
src=job/'checkpoints/global_step_90000'
read=lambda p:json.loads(p.read_bytes())
def listing():
    r=http.get(f'{HUB}/api/v1/models/{REPO}/repo/files',params=dict(Revision='master',Recursive='true'),timeout=60)
    r.raise_for_status()
    return {x['Path']:x for x in r.json()['Data']['Files']}
current=listing()
assert current['model.safetensors']['Sha256']==base_sha
info=read(src/'size_policy.json')
assert info['gar_parent']==info['base_model'] and Path(info['base_model']).name=='sidney-pi05-robotwin-e49e2ab'
assert info['base_model']==info['trained_from'] and info['step']==90000 and info['gar_guided']
d=torch.load(src/weight,weights_only=True,mmap=True,map_location='cpu')
assert d['gar_format']=='gar-ae-125' and d['step']==90000 and len(d['keys'])==814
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
write(out/'evaluation.json',dict(task='put_object_cabinet',horizon=100,denoise=1,limit=700,widths=[16],
    styles=['normal','fast','careful','lift_high'],recommended={'style':'fast','cfg':1},seeds=192,success=189,success_steps_median=222,
    all_styles_cfg1=dict(normal=186,fast=189,careful=188,lift_high=186),total=749,episodes=768,
    base_sha256=base_sha,frozen_sha256=d['frozen_sha256'],weight_sha256=sha,initialization='multitask-native',
    data='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221 / gar/166',evaluation='evaluation/gar174-dec26'))
(out/'README.md').write_text("""# GAR 174 · 90k hundred-action milestone

RoboTwin put_object_cabinet, one denoising step, 100 actions per proposal, up to 700 actions. The 90,000-step checkpoint of a 100,000-step run reached 749/768 over normal, fast, careful and lift_high with CFG 1. Per style the scores are 186, 189, 188 and 186 on the same 192 scenes. Fast has a median of 222 steps on successful trials. Include Style: fast. before the task instruction. Reactive evaluation can truncate an action proposal. Some evaluation scenes also supplied recovery or follow examples.

The inference expert has 210 tensors including its mask projection. Convert model.safetensors at the recorded SHA-256 using the original Sidney e49e2ab RLinf conversion. Set base_model, trained_from and gar_parent to the resulting native directory. Training started directly from the multitask base. Use the GAR loader at horizon 100. The expert is an inference checkpoint without optimizer state.

[Evaluation and runtime notes](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/72e1700c375940d9f2115387683c70e6791971e3/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/198_results179.md) · [Training data gar/166 and evaluation/gar174-dec26](https://modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221)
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
write(here/'model-pre180.json',record)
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
    api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=2,commit_message='Archive GAR H100 step 90000 with fast CFG 1 and model lineage')
for i in range(12):
    post=listing()
    if files.keys()<=post.keys():break
    time.sleep(4)
assert all(post[n]['Size']==v['bytes']for n,v in files.items()) and post[sub+'/'+weight]['Sha256']==sha
write(here/'model-published180.json',record)
for n in files.keys()-current.keys():verify(n)
write(here/'model-verified180.json',dict(record,verified=len(files)))
print('done',len(files))
