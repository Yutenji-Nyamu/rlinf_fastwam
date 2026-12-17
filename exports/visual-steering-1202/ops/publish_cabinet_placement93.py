"""Append the chosen placement 25k guide only to the existing drawer archive."""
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

ROOT = B / 'size-ranking-1207/cabinet-priority/iteration75'
SUB = 'prompts/put_object_cabinet/placement75-256-adamw-step25000'
LINK = f'{URL}/files?path={SUB}'
DOC = ('https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/'
       'docs/rpent_robotwin_pi05/visual_steering_20261202/187_PLACEMENT_25K.md')
GIT = 'https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/35615e6d4814c1e6da493be95a2788df2475faae/exports/visual-steering-1202'
TAG = 'cabinet-placement75-final-25000'
OLD = 'cabinet-placement75-route-only-44500'
PARENT = '9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
GUIDE = 'c0f528ee8058589437021b64c7efca45b074464027cbbd828a9c67ab58b6c0b6'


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
    for route in (['task'], ['regrasp','task'], ['recenter','task']):
        with use_prompt_route(route):
            for key, pair in zip(route, selected_pairs(net), strict=True):
                for side in ('vision', 'action'):
                    assert torch.equal(getattr(pair, side), expected[key][side])


def prepare(stage, probe, ls):
    from size_runtime import EVALUATION
    jobs = B.parents[1]/'models/cabinet-clean-192'
    spec = read(jobs/TAG/'size_slots.json')
    prior = read(jobs/OLD/'size_slots.json')
    source = Path(spec['tables']['recenter']['checkpoint'])
    assert source == jobs/'slot2-placement75-256-adamw/checkpoints/global_step_25000'
    assert read(source/'size_complete.json')['step'] == 25000
    previous = Path(prior['tables']['recenter']['checkpoint'])
    assert previous.name == 'global_step_44500'
    prior['tables']['recenter']['checkpoint'] = str(source)
    assert prior == spec and spec['scheduler'] == 'cabinet-placement75'
    root = Path(spec['base_model'])
    revision = read(root/'conversion_manifest.json')['source_revision']
    assert revision == 'e49e2ab6c11f07511573b67261bd129e88d0a416'
    assert ls['model.safetensors']['Sha256'] == PARENT
    assert ls['model.safetensors']['Size'] == 9354050752
    assert digest(source/'size_prompt.pt') == GUIDE
    paths = {k: Path(v['checkpoint']) for k,v in spec['tables'].items()}
    assert digest(paths['task']/'size_prompt.pt') == SHA
    assert paths['regrasp'].name == 'global_step_46500'
    hashes = {'model.safetensors':PARENT}
    for entry, saved in [(TASK, paths['task']), (REGRASP, paths['regrasp']), (RECENTER, previous)]:
        dest = probe/entry
        dest.mkdir(parents=True)
        for name in ('size_prompt.pt','size_policy.json'):
            key = entry+'/'+name
            (dest/name).write_bytes(fetch(key))
            hashes[key] = digest(dest/name)
            assert hashes[key] == ls[key]['Sha256']
        assert hashes[entry+'/size_prompt.pt'] == digest(saved/'size_prompt.pt')
    target = stage/SUB
    target.mkdir(parents=True)
    shutil.copyfile(source/'size_prompt.pt', target/'size_prompt.pt')
    info = read(source/'size_policy.json')
    assert (info['stage'],info['rows'],info['step']) == ('guide',256,25000)
    write(target/'size_policy.json',dict(info, base_model='native'))
    tables = {k:dict(v, checkpoint=('../'+Path(REGRASP).name if k=='regrasp' else '.'))
              for k,v in spec['tables'].items()}
    portable = dict(spec, tables=tables, base_model='native')
    write(target/'size_slots.json', portable)
    held = _read(probe/TASK/'size_prompt.pt')['task']
    recovery = _read(probe/REGRASP/'size_prompt.pt')
    selected = _read(target/'size_prompt.pt')
    assert selected['order'] == ['guide','task']
    for key in ('task','guide'):
        assert sum(t.numel() for t in selected[key].values()) == 786432
        assert all(torch.isfinite(t).all() and t.dtype==torch.float32 for t in selected[key].values())
    for side in ('vision','action'):
        assert torch.equal(held[side], selected['task'][side])
        assert torch.equal(held[side], recovery['task'][side])
    expected = dict(task=held, regrasp=recovery['guide'], recenter=selected['guide'])
    shutil.copytree(target, probe/SUB)
    verify_bank(probe/SUB,portable,expected)
    cohort = read(B/'public/cabinet-train-origin192-v1.json')
    def wins(tag):
        folder = EVALUATION/(tag+'-cabinet-train-origin192-v1')/'formal/A'
        summary = read(folder/'summary.json')
        assert summary['n'] == 192 and summary['language_protocol'] == cohort['sha256']
        assert Path(summary['checkpoint']) == jobs/tag
        result = {s for s in cohort['seeds'] if read(folder/f'seed-{s}/result.json')['native_success']}
        assert len(result) == summary['success']
        return result
    before, after = wins(OLD), wins(TAG)
    assert (len(before),len(after)) == (181,184)
    assert sorted(after-before)==[563,1008,1176,1954] and sorted(before-after)==[1519]
    evidence = read(ROOT/'progress.json')['placement75']['final']
    assert evidence['step'] == 'global_step_25000' and evidence['success'] == 184
    write(target/'evaluation.json', dict(condition='A', cohort_sha256=cohort['sha256'], n=192,
          batch_width=16, denoising_steps=10, horizon=50, limit=700, success=184,
          placement_sha256=GUIDE, upstream_revision=revision, dependencies=hashes,
          failed=sorted(set(cohort['seeds'])-after), triggered=evidence['triggered'],
          triggered_wins=evidence['triggered_wins'], outside_sources=evidence['outside_sources'],
          vs_same_router_44500=dict(base=181,gained=sorted(after-before),lost=sorted(before-after))))
    (target/'README.md').write_text(f"""# 抽屉 · 放置纠偏续训 25,000 步

本目录对应固定 192 局中的 184 局成功（95.8%）。放置纠偏由回中 44.5k 初始化，追加 25k 步。对照同一调度下的旧回中 181 局成功，新成功 4 局，损失 1 局。10 次触发中成功 9 次。

1. 将本目录与同级的 [旧重抓 46.5k]({URL}/files?path={REGRASP}) 一起下载。本目录的 size_prompt.pt 已含槽 1 任务 50k 及槽 2 放置 25k，两端各 256 行。重抓从相邻目录读取。回中 44.5k 只用于训练初始化。
2. 将仓库根目录原版基座按[转换说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)转换成 RLinf 格式。将 size_slots.json 和两个 size_policy.json 里的 base_model 统一改为转换后的绝对路径。
3. 使用 [cabinet-placement75 调度]({GIT}/inference/cabinet_route75.py)、[固定 16 推理服务]({GIT}/ops/cabinet_policy73.py) 和[原生评测]({GIT}/inference/size_eval_episode.py)。每次预测 50 步，10 步去噪，槽 1 常驻，两份槽 2 互斥。采用固定场景、指令与噪声，见[复现命令]({DOC})。

size_prompt.pt 的 SHA-256 为 {GUIDE}。本目录只备份推理提示、相对配置与评测依据。
""", encoding='utf8')
    files = {p.name:digest(p) for p in target.iterdir()}
    assert set(files) == {'size_prompt.pt','size_slots.json','size_policy.json','README.md','evaluation.json'}
    assert all(b'/data/' not in p.read_bytes() and b'chenyiteng' not in p.read_bytes()
               for p in target.iterdir() if p.suffix != '.pt')
    return files, hashes, expected


def main(publish):
    assert REPO == OWNER+'/SidneyXie-pi05_robotwin-backup' and ModelScopeConfig.get_user_info()[0] == OWNER
    ls = listing()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage,probe = Path(tmp)/'archive',Path(tmp)/'verified'
        files,hashes,expected = prepare(stage,probe,ls)
        card = fetch('README.md').decode()
        assert all(k in card for k in [TASK,REGRASP,RECENTER])
        print('prepared',files,flush=True)
        if not publish: return
        existing = {k for k in ls if k.startswith(SUB+'/')}
        if not existing:
            assert SUB not in card
            (stage/'README.md').write_text(card.rstrip()+f'\n- [抽屉 · 放置纠偏 25k]({LINK}) · 槽 1 50k、重抓 46.5k、放置 25k，固定批量 16，184/192。\n',encoding='utf8')
            assert fetch('README.md').decode()==card
            HubApi(endpoint=HUB).upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=3,
                       commit_message='Archive selected drawer placement 25k with its fixed-width inference configuration')
        remote=listing()
        for name,h in files.items():
            key = SUB+'/'+name
            (probe/key).write_bytes(fetch(key))
            assert digest(probe/key)==h==remote[key]['Sha256'], name
        assert SUB in fetch('README.md').decode()
        verify_bank(probe/SUB,read(probe/SUB/'size_slots.json'),expected)
        receipt = dict(repo=REPO,url=LINK,revision=remote[SUB+'/size_prompt.pt']['Revision'],
                       files=files,dependencies=hashes,bytes=(probe/SUB/'size_prompt.pt').stat().st_size,
                       scheduler='cabinet-placement75',score=[184,192],routes_verified=['task','regrasp+task','recenter+task'])
        write(ROOT/'public-placement-25000.json',receipt)
        print('verified',LINK,receipt['revision'],receipt['bytes'],flush=True)


if __name__ == '__main__':main(sys.argv[1:]==['publish'])
