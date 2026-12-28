"""Prepare the inference-only expert archive on the same server. No network operations."""
import re,os,json,hashlib,torch
from pathlib import Path
from gar_ae124 import EXPERT
here=Path(__file__).resolve().parent
B=here.parents[4]
assert __debug__
REPO='yutenjiNyamu/SidneyXie-pi05_robotwin-backup'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,o):
    assert p.resolve()==p
    p.write_text(json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
weight='actor/model_state_dict/full_weights.pt'
root='experts/multitask/'
sub=root+'gar182-h160-180000'
parent="native"
base_sha='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
stage=Path('/data2')/Path.home().name/'gar182-winner-model'
out=stage/sub
out.mkdir(exist_ok=True,parents=True)
assert out.resolve()==out
jobs=B.parents[1]/'models/cabinet-clean-192'
job=jobs/'gar182-five'
src=jobs.parent/'protected-eval/gar182-five-177500-20261228/global_step_180000'
read=lambda p:json.loads(p.read_bytes())
assert read(here.parent/'midarchive182/model-verified182.json')['base']==base_sha
info=read(src/'size_policy.json')
assert info['gar_parent']==info['base_model'] and Path(info['base_model']).name=='sidney-pi05-robotwin-e49e2ab'
assert info['base_model']==info['trained_from'] and info['step']==180000 and info['gar_guided']
d=torch.load(src/weight,weights_only=True,mmap=True,map_location='cpu')
assert d['gar_format']=='gar-ae-125' and d['step']==180000 and len(d['keys'])==814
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
assert sha=='c2d99248a76653a7852ce88008757ca48e0f73ee5362eff279f8d5fb1964e27e'
assert recipe['batch']==32 and recipe['optimizer']['total_training_steps']==200000
follow=read(here.parent.parent/'handoff182/joint/follow/180000.json')
assert follow['groups']==778 and len(follow['rows'])==778
summary=read(here/'final-choice.json')
assert summary['complete'] and summary['best_normal_by_count']==[180000]
assert len(read(here/'published-final.json')['files'])==36 and read(here/'model-verified185.json')['verified']==5
counts={k:v['180000-normal']for k,v in summary['counts'].items()}
assert sum(counts.values())==867 and len(counts)==5
write(out/'evaluation.json',dict(horizon=160,step=180000,denoise=1,styles=['normal'],reactive=True,success_by_task=counts,success=867,episodes=960,cfg=1,seeds_per_task=192,
    selection='highest total on the 960 paired normal-style evaluation episodes',follow=follow['summary'],base_sha256=base_sha,frozen_sha256=d['frozen_sha256'],weight_sha256=sha,
    dataset='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221',evaluation='evaluation/gar182-final',pool='evaluation/gar182-100k/hub182_pool.json'))
(out/'README.md').write_text("""# GAR 182 · five tasks · 180,000 updates

This inference snapshot has the highest normal-style score among 177,500, 180,000 and 200,000 updates of the joint run. It solved 867 of the 960 fixed, paired reactive tests (192 per task). Additional style evaluations used the separately retained 177,500-step expert. The frozen native pi0.5 backbone feeds one shared action expert. The five tasks are put_object_cabinet, handover_block, place_can_basket, place_cans_plasticbox and scan_object. The expert generates up to 160 actions in one denoising step.

Reconstruct the native directory from the repository model.safetensors at the SHA-256 in evaluation.json using the Sidney e49e2ab RLinf conversion. Set base_model, trained_from and gar_parent in size_policy.json to that directory. Load all 210 tensors including gar_mask_proj with the GAR loader. Set the horizon to 160. The original experiment retained the 180,000-step expert for inference and the 200,000-step two-rank checkpoint separately for resuming.

[Code and setup](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/ad5e3400787955cde8a2bc1f24acede64a8292eb/docs/rpent_robotwin_pi05/visual_steering_20261202/gar) · [Training pool](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json) · [Final evaluation volumes](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar182-final)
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
write(here/'winner-files.json',record)
print("validated",len(files),sha)
