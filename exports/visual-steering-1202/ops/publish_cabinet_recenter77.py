"""Publish the chosen recenter 44.5k only, with both evaluated routes."""
import hashlib,json,sys,shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import requests,torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B, OWNER, HUB, BRANCH, digest, write
from publish_cabinet_slot1 import GIT, REPO, SHA, read
from publish_cabinet_regrasp_46500 import SUB as REGRASP
from publish_cabinet_regrasp_pools import WORK
sys.path.insert(0,str(B/'training'))
from size_prompts import _read,load_slot_bank,use_prompt_route,selected_pairs

ROOT=WORK.parent/'controlled-73'
SUB="prompts/put_object_cabinet/recenter-256-adamw-step44500"
URL=f"{HUB}/models/{REPO}"
LINK=f"{URL}/files?path={SUB}"
session=requests.Session()
session.trust_env=False

def fetch(name):
    r=session.get(f"{URL}/resolve/master/{name}",timeout=90,headers={"Cache-Control":"no-cache"})
    r.raise_for_status()
    return r.content

def prepare(stage,mirror):
    items={row['name']:row for row in read(ROOT/'request.json')['rows']}
    row=items['recenter-44500']
    src=Path(row['checkpoint'])
    assert src.name=='global_step_44500' and read(src/'size_complete.json')['step']==44500
    spec=read(Path(row['weight'])/'size_slots.json')
    new=read(src.parents[2]/'cabinet-placement75-route-only-44500/size_slots.json')
    assert new==dict(spec,scheduler='cabinet-placement75') and spec['scheduler']=='cabinet-recenter-v1'
    for name,model in [('task','task-50000'),('regrasp','regrasp-46500'),('recenter','recenter-44500')]:
        assert spec['tables'][name]['checkpoint']==items[model]['checkpoint']
    assert items['task-50000']['sha256']==SHA
    recovery=mirror/REGRASP
    recovery.mkdir(parents=True)
    for f in ['size_policy.json','size_prompt.pt']:
        (recovery/f).write_bytes(fetch(REGRASP+'/'+f))
    assert digest(recovery/'size_prompt.pt')==items['regrasp-46500']['sha256']
    target=stage/SUB
    target.mkdir(parents=True)
    shutil.copyfile(src/'size_prompt.pt',target/'size_prompt.pt')
    sha=digest(target/'size_prompt.pt')
    assert sha==row['sha256'] and sha.startswith('9cdb640c7291')
    meta=read(src/'size_policy.json')
    assert meta['step']==44500 and meta['stage']=='guide'
    write(target/'size_policy.json',dict(meta,base_model='native'))
    tables=dict(task=dict(checkpoint='.',table='task'),recenter=dict(checkpoint='.',table='guide'),
                regrasp=dict(checkpoint='../'+recovery.name,table='guide'))
    outputs={'size_slots.json':'cabinet-placement75','size_slots.original.json':'cabinet-recenter-v1'}
    for f,mode in outputs.items():write(target/f,dict(tables=tables,base_model='native',scheduler=mode))
    current=_read(target/'size_prompt.pt')
    previous=_read(recovery/'size_prompt.pt')
    frozen=_read(Path(items['task-50000']['checkpoint'])/'size_prompt.pt')
    assert current['order']==['guide','task']
    for side in ('vision','action'):
        assert torch.equal(current['task'][side],previous['task'][side]) and torch.equal(current['task'][side],frozen['task'][side])
    for key in ('task','guide'):
        assert sum(p.numel()for p in current[key].values())==786432 and all(torch.isfinite(p).all()for p in current[key].values())
    local=mirror/SUB
    shutil.copytree(target,local)
    for f in outputs:
        probe=torch.nn.Linear(1,1)
        probe.pi05=True
        probe.embed_prefix=probe.embed_suffix=lambda *args: None
        load_slot_bank(probe,local,read(local/f))
        for route in (['task'],['regrasp','task'],['recenter','task']):
            with use_prompt_route(route):
                pairs=selected_pairs(probe)
                for key,pair in zip(route,pairs,strict=True):
                    state=previous if key=='regrasp' else current
                    for side in ('vision','action'):
                        assert torch.equal(getattr(pair,side),state[tables[key]['table']][side])
    metrics=read(ROOT/'stability77.json')['route_only']
    baseline=read(ROOT/'complete.json')['recenter-44500']
    assert baseline['success']==178 and metrics['success']==181
    assert metrics['vs_original']==dict(gained=[223,1097,1842],lost=[])
    cohort=read(B/'public/cabinet-train-origin192-v1.json')
    first=set(read(ROOT/'recenter-44500.json')['wins'])
    assert len(first)==178
    write(target/'evaluation.json',dict(checkpoint_sha256=sha,task_sha256=SHA,
          regrasp_sha256=items['regrasp-46500']['sha256'],batch_width=16,
          cohort_sha256=cohort['sha256'],n=192,original=baseline,placement75=metrics,
          original_wins=sorted(first),placement75_wins=sorted(first.union(metrics['vs_original']['gained']))))
    (target/'README.md').write_text(f"""# 抽屉 · 回中提示 44,500 步

本目录的 size_prompt.pt 含任务槽 1 的 50k 原表及槽 2 回中提示 44.5k。两端各 256 行。冻结基座和槽 1，用 AdamW、双卡总批量 32 训练回中。SHA-256 为 `{sha}`。

## 复现评测

1. 依照[转换说明]({BRANCH}/environment/RUN.md)准备 π0.5 基座。在运行目录放置指向转换目录的 native 链接。
2. 下载本目录和同级 [重抓 46.5k]({URL}/files?path={REGRASP}) 目录，保留相对位置。重抓与回中每次只用一个，任务提示常驻。加载器 [load_slot_bank]({GIT}/training/size_prompts.py) 会按 size_slots.json 加载三张提示。
3. 在[项目环境]({GIT})使用[推理服务]({GIT}/ops/cabinet_policy73.py)与[抽屉评测]({GIT}/inference/size_eval_episode.py)。采用[固定 192 局]({GIT}/public/cabinet-train-origin192-v1.json)、计算宽度 16、每次规划 50 步。新调度需要仿真特权信息和 CPU 预演。[接管实现]({GIT}/inference/cabinet_route75.py)。
4. 默认 size_slots.json 对应已实测的新调度 cabinet-placement75，181/192。复现原回中调度时，在本地副本把 size_slots.original.json 复制为 size_slots.json，对应 178/192。两者使用同一份权重。相较旧调度，新增 223、1097、1842，未丢失成功。详见 evaluation.json。此权重是后续放置纠偏的初始化版本。
""",encoding='utf-8')
    files={p.name:digest(p)for p in target.iterdir()}
    assert set(files)==set(outputs)|{'README.md','evaluation.json','size_prompt.pt','size_policy.json'}
    assert all(b'/data/' not in p.read_bytes() and b'chenyiteng' not in p.read_bytes()for p in target.iterdir() if p.suffix!='.pt')
    return files

def main(publish):
    assert REPO==OWNER+'/SidneyXie-pi05_robotwin-backup' and ModelScopeConfig.get_user_info()[0]==OWNER
    api=HubApi(endpoint=HUB)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/'release'
        files=prepare(stage,Path(tmp)/'probe')
        card=fetch('README.md').decode()
        assert REGRASP in card and 'slot1-256-adamw-step50000' in card
        print('checked',files,flush=True)
        if not publish:return
        if SUB not in card:
            (stage/'README.md').write_text(card.rstrip()+f"\n- [put_object_cabinet · task 50k + regrasp 46.5k + recenter 44.5k]({LINK}) · fixed 16, placement75 181/192, original router 178/192.\n",encoding='utf-8')
            assert fetch('README.md').decode()==card
            api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=3,
                    commit_message='Save selected recenter 44500 with original and placement75 routing')
        for name,h in files.items():assert hashlib.sha256(fetch(SUB+'/'+name)).hexdigest()==h,name
        assert SUB in fetch('README.md').decode()
        receipt=dict(url=LINK,files=files,weight_bytes=(stage/SUB/'size_prompt.pt').stat().st_size,original=178,placement75=181)
        write(ROOT/'public44500.json',receipt)
        print('verified',LINK,receipt['weight_bytes'])
if __name__=='__main__':main(sys.argv[1:]==['publish'])
