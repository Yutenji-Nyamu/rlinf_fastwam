"""Publish only the requested regrasp 46.5k pair, preserving the prior 46.5k release."""
import sys
import json
import shutil
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
import torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B, OWNER, HUB, BRANCH, digest, write
from publish_cabinet_slot1 import GIT, REPO, SHA
from publish_cabinet_regrasp_pools import WORK, REPO as POOLS, read

SUB="prompts/put_object_cabinet/regrasp-256-adamw-step46500"
URL=f"{HUB}/models/{REPO}"
LINK=f"{URL}/files?path={SUB}"

def prepare(stage):
    sys.path.insert(0,str(B/"training"))
    from size_prompts import _read,load_slot_bank,use_prompt_route,selected_pairs
    selected=read(WORK/"extend-50k/results-best.json")
    src=Path(selected["checkpoint"])
    parent=Path(read(WORK.parent/"slot1-selected.json")["parents"]["task"])
    assert digest(parent/"size_prompt.pt")==SHA and parent.name=="global_step_50000"
    assert src.name=="global_step_46500" and read(src/"size_complete.json")["step"]==46500
    original=read(src.parents[2]/"regrasp50k-best/size_slots.json")
    assert original["tables"]==dict(task=dict(checkpoint=str(parent),table="task"),
                                   regrasp=dict(checkpoint=str(src),table="guide"))
    assert original["scheduler"]=="cabinet-regrasp-v1"
    meta=read(src/"size_policy.json")
    assert meta["base_model"]==original["base_model"] and meta["stage"]=="guide"
    dst=stage/SUB
    write(dst/"size_policy.json",dict(meta,base_model="native"))
    spec=dict(original,base_model="native",tables={k:dict(t,checkpoint=".") for k,t in original["tables"].items()})
    write(dst/"size_slots.json",spec)
    target=dst/"size_prompt.pt"
    shutil.copyfile(src/target.name,target)
    frozen=_read(parent/target.name)
    joined=_read(target)
    assert joined["order"]==["guide","task"] and set(joined)=={"task","guide","order"}
    for key in joined["order"]:
        assert sum(t.numel() for t in joined[key].values())==786432
        assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in joined[key].values())
    for side in ("vision","action"):
        assert torch.equal(joined["task"][side],frozen["task"][side])
    probe=torch.nn.Linear(1,1)
    probe.pi05=True
    probe.embed_prefix=probe.embed_suffix=lambda *args: None
    load_slot_bank(probe,dst,spec)
    for route in (["task"],["regrasp","task"]):
        with use_prompt_route(route):
            for name,pair in zip(route,selected_pairs(probe),strict=True):
                for side in ("vision","action"):
                    assert torch.equal(getattr(pair,side),joined[spec["tables"][name]["table"]][side])
    bank=read(B/"public/cabinet-train-origin192-v1.json")
    cases=selected["cases"]
    assert selected["protocol"]==bank["sha256"] and [c["seed"] for c in cases]==bank["seeds"]
    assert len(cases)==192 and sum(r["before"] for r in cases)==173 and sum(r["after"] for r in cases)==184
    assert sum(r["used"] for r in cases)==7 and sum(r["used"] and r["after"] for r in cases)==5
    sha=digest(target)
    assert sha==digest(src/target.name)
    write(dst/"evaluation.json",dict(task=bank["task"],cohort_sha256=bank["sha256"],noise_panel=1,
        checkpoint_sha256=sha,parent_sha256=SHA,steps=dict(task=50000,guide=46500),
        summary=selected["all"],recovery_sources=selected["recovery_sources"],remainder=selected["remainder"],
        pool_source_seeds=read(WORK/"start.json")["seeds"],cases=cases))
    (dst/"README.md").write_text(f"""# 放物品进抽屉 · 首抓恢复

这里保存的是实际评测的一个组合文件，包含常驻的整任务槽 1（50,000 步）和首抓恢复提示（46,500 步）。每份提示图文端与动作端各 256 行，共 786,432 个 FP32 参数。文件 SHA-256 为 `{sha}`。槽 1 两张表与本仓库单独发布的 50k 提示逐值相同。

基座来自 [SidneyXie/pi05_robotwin](https://huggingface.co/SidneyXie/pi05_robotwin)，原始权重和归一化信息在仓库根目录。提示由本项目训练。冻结基座和槽 1，重抓表从槽 1 初始化，AdamW，B32，[专家完整轨迹、关键抓取段、成功恢复三池]({HUB}/datasets/{POOLS}) 的抽样权重为 1∶2∶3。

## 推理

1. 按[原始基座转换说明]({BRANCH}/environment/RUN.md)生成 native 目录。工作目录下的 native 应指向该目录，可使用软链接。
2. 在[项目分支]({GIT})的运行环境中把本目录作为模型路径，保留 size_slots.json、size_policy.json 与 size_prompt.pt 三个文件。使用[服务]({GIT}/inference/size_policy_service.py)和[评测入口]({GIT}/inference/size_eval_episode.py)。如果使用绝对路径，将两个 JSON 中的 base_model 都指向同一个转换目录。
3. 默认只启用 task。检测到推走或抬空后，在动作块边界切换为 regrasp、task，抓稳抬起且抽屉已开后交回 task。恢复判断使用仿真接触和位姿信息。请勿全程同时启用两张提示。[切换代码]({GIT}/inference/cabinet_regrasp_slots.py) · [三档训练与逐局核验]({GIT}/ops/cabinet_regrasp_experiment.py)

## 成绩与归因

固定 [192 局]({GIT}/public/cabinet-train-origin192-v1.json) 从单槽 173 局成功到组合 184 局成功。七局触发恢复，其中 877、929、964、1242、1895 成功。另有六局新增成功一直在用单槽。动态批量可能改变动作，不能把十一局全部归因于重抓。八个教师示范来源也在此次评测中。逐局记录、触发和交还步见 evaluation.json。仅 877、964 和 1242 的接手前输入、动作和状态与单槽对照完全相同。[六档对照与分析](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/95ee6408cfc857835d362b88cbafa5096b8a7a42/docs/rpent_robotwin_pi05/visual_steering_20261202/143_CABINET_REGRASP_50K.md)。
""",encoding="utf8")
    return sha

def main():
    assert ModelScopeConfig.get_user_info()[0]==OWNER
    api=HubApi(endpoint=HUB)
    http=requests.Session()
    http.trust_env=False
    def fetch(name):
        r=http.get(f"{URL}/resolve/master/{name}",timeout=90,headers={"Cache-Control":"no-cache"})
        r.raise_for_status()
        return r.content
    with TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)
        sha=prepare(stage)
        card=fetch("README.md").decode("utf8")
        assert "step27000" in card and "SidneyXie" in card and "slot1-256-adamw-step50000" in card
        if SUB not in card:
            (stage/"README.md").write_text(card.rstrip()+f"\n- [put_object_cabinet · task 50k + regrasp 46.5k]({LINK}) · 184/192, 7 switches, 5 successes after switching. [Three training pools]({HUB}/datasets/{POOLS})\n",encoding="utf8")
        folder=stage/SUB
        files={p.name:digest(p) for p in folder.iterdir()}
        assert set(files)=={"README.md","size_policy.json","size_slots.json","evaluation.json","size_prompt.pt"}
        print("ready",sha,flush=True)
        api.upload_folder(repo_id=REPO,repo_type="model",folder_path=tmp,max_workers=3,
                          commit_message="Archive the paired cabinet 50k task and 46.5k recovery policy, routing and episode records")
        for name,h in files.items():
            assert hashlib.sha256(fetch(SUB+"/"+name)).hexdigest()==h,name
        assert SUB in fetch("README.md").decode("utf8")
        receipt=dict(repo=REPO,url=LINK,path=SUB,files=files,weight_bytes=(folder/"size_prompt.pt").stat().st_size,
                     success=184,n=192,switched=7,success_after_switch=5)
        write(WORK/"extend-50k/public-prompts-46500.json",receipt)
        print("public",LINK,sha,flush=True)

if __name__=="__main__":
    main()
