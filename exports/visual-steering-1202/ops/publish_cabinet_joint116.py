"""Append the four selected drawer prompts, joint 191 recipe to the existing drawer archive."""
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B, HUB, OWNER, digest, write
from publish_cabinet_slot1 import SHA, SUB as TASK, REPO, read
from publish_cabinet_recenter77 import REGRASP, SUB as RECENTER, URL, fetch, session
from size_prompts import _read, load_slot_bank, use_prompt_route, selected_pairs

ROOT = B / 'size-ranking-1207/cabinet-priority/iteration113'
SUB = 'prompts/put_object_cabinet/joint113-256-adamw-place36000-retry40000-prevent22500'
LINK = f'{URL}/files?path={SUB}'
DOC = ('https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/'
       'docs/rpent_robotwin_pi05/visual_steering_20261202/231_DRAWER_191.md')
GIT = 'https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/b04fddf82d94919f3759b4e3ca21e0bae516d21e/exports/visual-steering-1202'
TAG = 'cabinet-joint113-prevent113-early-22500'
OLD = 'cabinet-joint93-mix108b-36000-40000-34500'
PARENT = '9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
GUIDE = '1a92d5442398a25661e7afef2619dec91e721a32bf9f9374bdf60f062451270d'


def listing():
    r = session.get(f'{HUB}/api/v1/models/{REPO}/repo/files',
                    params=dict(Revision='master', Recursive='true'), timeout=45)
    r.raise_for_status()
    return {x['Path']:x for x in r.json()['Data']['Files']}


def verify_bank(probe, spec, expected):
    net = torch.nn.Linear(1, 1)
    net.pi05 = True
    net.embed_prefix = net.embed_suffix = lambda *a: None
    load_slot_bank(net, probe, spec)
    for route in (['task'], ['regrasp','task'], ['recenter','task'], ['prevent','task']):
        with use_prompt_route(route):
            for key, pair in zip(route, selected_pairs(net), strict=True):
                for side in ('vision', 'action'):
                    assert torch.equal(getattr(pair, side), expected[key][side])


def prepare(stage, probe, ls):
    from size_runtime import EVALUATION
    jobs = B.parents[1]/'models/cabinet-clean-192'
    spec = read(jobs/TAG/'size_slots.json')
    assert spec['scheduler']=='cabinet-joint113'
    paths={k:Path(v['checkpoint'])for k,v in spec['tables'].items()}
    exp={'task':('prompt-task',50000),'regrasp':('slot2-retry75',40000),
         'recenter':('slot2-placement75',36000),'prevent':('slot2-prevent113',22500)}
    assert set(paths)==set(exp)
    target=stage/SUB
    assert ls['model.safetensors']['Sha256']==PARENT
    assert read(Path(spec['base_model'])/'conversion_manifest.json')['source_revision']=='e49e2ab6c11f07511573b67261bd129e88d0a416'
    expected={}
    hashes={'model.safetensors':PARENT}
    tables={}
    for key,(name,step)in exp.items():
        source=paths[key]
        assert source==jobs/f'{name}-256-adamw/checkpoints/global_step_{step}'
        assert read(source/'size_complete.json')['step']==step
        folder=target/key
        folder.mkdir(parents=True)
        info=read(source/'size_policy.json')
        table=spec['tables'][key]['table']
        print(key,info['stage'],info['step'],flush=True)
        assert info['step']==step and info['rows']==256
        write(folder/'size_policy.json',dict(info,base_model='native'))
        shutil.copyfile(source/'size_prompt.pt',folder/'size_prompt.pt')
        hashes[key]=digest(folder/'size_prompt.pt')
        data=_read(folder/'size_prompt.pt')
        expected[key]=data[table]
        assert sum(t.numel()for t in expected[key].values())==786432
        assert all(torch.isfinite(t).all() and t.dtype==torch.float32 for t in expected[key].values())
        for side in ('vision','action'):
            assert torch.equal(data['task'][side],expected['task'][side])
        tables[key]=dict(spec['tables'][key],checkpoint=key)
    assert hashes['task']==SHA and hashes['recenter']==GUIDE
    portable=dict(spec,tables=tables,base_model='native')
    write(target/'size_slots.json',portable)
    cohort=read(B/'public/cabinet-train-origin192-v1.json')
    def wins(tag):
        folder = EVALUATION/(tag+'-cabinet-train-origin192-v1')/'formal/A'
        summary = read(folder/'summary.json')
        assert summary['n'] == 192 and summary['language_protocol'] == cohort['sha256']
        assert Path(summary['checkpoint']) == jobs/tag
        result = {s for s in cohort['seeds'] if read(folder/f'seed-{s}/result.json')['native_success']}
        assert len(result) == summary['success']
        return result
    before,after=wins(OLD),wins(TAG)
    assert len(before)==188 and len(after)==191 and sorted(after-before)==[70,819,964] and not before-after
    assert sorted(set(cohort['seeds'])-after)==[892]
    write(target/'evaluation.json',dict(tag=TAG,condition='A',cohort_sha256=cohort['sha256'],
         batch_width=16,horizon=50,limit=700,denoising_steps=10,success=191,n=192,
         failed=[892],sha256=hashes,vs_joint93=dict(base=188,gained=[70,819,964],lost=[])))
    (target/'README.md').write_text(f"""# 抽屉任务 · 三路恢复提示 36k / 40k / 续训 22.5k 联合版

正式完整评测 191/192（99.48%）。模型为本仓 π0.5 基座。槽 1 的 task 50k 常驻。槽 2 按 cabinet-joint113 调度互斥调用 regrasp 重抓 40k、recenter 放置纠偏 36k、prevent 防推续训 22.5k。本包已包含四份指定推理权重和相对目录配置。

1. 保持四个子目录结构。按[转换说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)转换仓库根目录多任务基座。将 size_slots.json 及四份 size_policy.json 的 base_model 换成本机转换后的绝对路径。
2. 用[评测适配]({GIT}/ops/cabinet_train113.py) 的 stage() 加载[新调度]({GIT}/ops/cabinet_route112.py)和撤臂后重拍，保持 reopen 关闭。使用[固定推理服务]({GIT}/ops/cabinet_policy73.py)及[原生评测]({GIT}/inference/size_eval_episode.py)。固定批量 16，每块 50 步，去噪 10 次，上限 700 步。正式 A 组与[复现配方]({DOC})一致。
3. 保留旧联合版全部 188 个成功，新增 819、964、70。剩余 892。防推从原 34.5k 初始化后再训 22.5k。评测文件包含摘要与 SHA-256。
""",encoding='utf8')
    files={p.relative_to(target).as_posix():digest(p)for p in target.rglob('*')if p.is_file()}
    assert set(files)=={f'{k}/{f}'for k in exp for f in ('size_prompt.pt','size_policy.json')}|{'README.md','evaluation.json','size_slots.json'}
    assert all(b'/data/' not in p.read_bytes() and b'chenyiteng' not in p.read_bytes() for p in target.rglob('*') if p.is_file() and p.suffix!='.pt')
    shutil.copytree(target,probe/SUB)
    verify_bank(probe/SUB,portable,expected)
    return files,hashes,expected


def main(publish):
    assert REPO == OWNER+'/SidneyXie-pi05_robotwin-backup' and ModelScopeConfig.get_user_info()[0] == OWNER
    ls = listing()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage,probe = Path(tmp)/'archive',Path(tmp)/'verified'
        files,hashes,expected = prepare(stage,probe,ls)
        card = fetch('README.md').decode()
        assert all(k in card for k in [TASK,REGRASP,RECENTER])
        print('prepared',len(files),flush=True)
        if not publish: return
        existing = {k for k in ls if k.startswith(SUB+'/')}
        if not existing:
            assert SUB not in card
            (stage/'README.md').write_text(card.rstrip()+f'\n- [抽屉 · 联合 191/192]({LINK}) · 任务 50k、重抓 40k、放置纠偏 36k、防推续训 22.5k，固定批量 16，191/192。\n',encoding='utf8')
            assert fetch('README.md').decode()==card
            HubApi(endpoint=HUB).upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=3,
                       commit_message='Archive selected drawer joint 191/192 with its fixed-width inference configuration')
        remote=listing()
        for name,h in files.items():
            key = SUB+'/'+name
            (probe/key).write_bytes(fetch(key))
            assert digest(probe/key)==h==remote[key]['Sha256'], name
        assert SUB in fetch('README.md').decode()
        verify_bank(probe/SUB,read(probe/SUB/'size_slots.json'),expected)
        receipt = dict(repo=REPO,url=LINK,revision=remote[SUB+'/size_slots.json']['Revision'],
                       files=files,dependencies=hashes,bytes=sum((probe/SUB/k).stat().st_size for k in files),
                       scheduler='cabinet-joint113',score=[191,192],routes_verified=['task','regrasp+task','recenter+task','prevent+task'])
        write(ROOT/'public-joint-191.json',receipt)
        print('verified',LINK,receipt['revision'],receipt['bytes'],flush=True)


if __name__ == '__main__':main(sys.argv[1:]==['publish'])
