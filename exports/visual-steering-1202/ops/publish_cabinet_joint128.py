"""Publish the user-selected 27k release. Preserve all older choices and evaluation reports."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from publish_cabinet_joint116 import (B, HUB, OWNER, PARENT, REPO, ROOT, URL, digest, fetch,
    listing, read, session, write, _read, load_slot_bank, use_prompt_route, selected_pairs)

TAG = 'cabinet-joint113-reopen113-early-22500-27000'
SUB = 'prompts/put_object_cabinet/joint113-256-adamw-place36000-retry40000-prevent22500-reopen27000'
LINK = f'{URL}/files?path={SUB}'
DOC = ('https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/'
       'docs/rpent_robotwin_pi05/visual_steering_20261202/drawer192/README.md')
WORK = ROOT/'milestone128'
ROUTES = [['task']] + [[k,'task'] for k in ('regrasp','recenter','prevent','reopen')]


def verify(folder, expected):
    net = torch.nn.Linear(1,1)
    net.pi05 = True
    net.embed_prefix = net.embed_suffix = lambda *a: None
    load_slot_bank(net,folder,read(folder/'size_slots.json'))
    for route in ROUTES:
        with use_prompt_route(route):
            for key, pair in zip(route,selected_pairs(net),strict=True):
                for side in ('vision','action'):
                    assert torch.equal(getattr(pair,side),expected[key][side])


def prepare():
    jobs = B.parents[1]/'models/cabinet-clean-192'
    spec = read(jobs/TAG/'size_slots.json')
    assert spec['scheduler']=='cabinet-joint113'
    assert read(Path(spec['base_model'])/'conversion_manifest.json')['source_revision']=='e49e2ab6c11f07511573b67261bd129e88d0a416'
    report=read(ROOT/'reopen113/early.json')
    assert report['tag']==TAG and report['success']==192 and not report['failed']
    target=WORK/'model'/SUB
    refs=read(WORK/'checks.json')['early']['slots']
    assert set(refs)==set(spec['tables'])=={x[0]for x in ROUTES}
    expected={}
    hashes={'model.safetensors':PARENT}
    tables={}
    lineage={'regrasp':('regrasp',46500),'recenter':('recenter',44500),'prevent':('prevent75',34500)}
    paths={k:Path(v['checkpoint'])for k,v in spec['tables'].items()}
    for k,(name,n) in lineage.items():
        paths['parents/'+k]=jobs/f'slot2-{name}-256-adamw/checkpoints/global_step_{n}'
    for key,p in paths.items():
        meta=read(p/'size_policy.json')
        step=int(p.name[12:])
        assert meta['step']==step and meta['rows']==256 and meta['base_model']==spec['base_model']
        dst=target/key
        dst.mkdir(parents=True,exist_ok=True)
        write(dst/'size_policy.json',dict(meta,base_model='native'))
        shutil.copyfile(p/'size_prompt.pt',dst/'size_prompt.pt')
        hashes[key]=digest(dst/'size_prompt.pt')
        data=_read(dst/'size_prompt.pt')
        if key in refs:
            table=spec['tables'][key]['table']
            assert hashes[key]==refs[key]['sha256'] and refs[key]['step']==step
            expected[key]=data[table]
            tables[key]=dict(table=table,checkpoint=key)
        else:
            assert 'guide' in data
        for side in ('vision','action'):
            assert torch.equal(data['task'][side],expected['task'][side])
        for role in data['order']:
            assert sum(t.numel()for t in data[role].values())==786432
            assert all(t.dtype==torch.float32 and torch.isfinite(t).all()for t in data[role].values())
    write(target/'size_slots.json',dict(spec,tables=tables,base_model='native'))
    verify(target,expected)
    evidence=read(WORK/'evidence/summary.json')
    assert evidence['tag']==TAG and evidence['n']==192 and evidence['routes']==report['routes']
    assert evidence['cohort']==read(B/'public/cabinet-train-origin192-v1.json')['sha256']
    assert (evidence['calls'],evidence['steps'])==(1108,49832)
    write(target/'evaluation.json',dict(evidence,condition='A',batch_width=16,horizon=50,limit=700,
          denoising_steps=10,success=192,failed=[],sha256=hashes))
    for name in ('formal-A-192.zip','episodes.json','892.mp4','recoveries.mp4','all.mp4'):
        dst=target/'evidence'/name
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(WORK/'evidence'/name,dst)
    (target/'README.md').write_text(f"""# 抽屉任务 · 右手重开 27k · 192/192

[复现索引、训练数据、环境和程序]({DOC})

基座为本仓多任务 π0.5，沿用原转换和归一化。槽 1 整任务 50k，槽 2 从重抓 40k、放置纠偏 36k、防推续训 22.5k、右手重开 27k 中按需启用一份。用于推理的五份提示见 size_slots.json，base_model 统一绑定转换后的基座。parents 只是重抓、纠偏和防推的上一代初始化权重，不加载到评测中。

正式 A 组的 192 个固定场景全部从头运行，固定批量 16，每次 50 步，10 次去噪，最多 700 步。右手重开只触发在 892，第 135 步接手，第 319 步交回，第 397 步成功。三份重开权重都满分，本次选定 27k，原自动同分记录保留 30k。

evidence 下 892、20 局恢复和全部 192 局的 MP4 为真实推理时刻分镜，每次观测显示一秒，帧间实际动作数不等。episodes.json 逐局列出步数和触发记录。formal-A-192.zip 保存原始三相机观测、状态、动作、路由、噪声种子、判分和首尾图，已移除本机模型路径。
""",encoding='utf8')
    files={p.relative_to(target).as_posix():digest(p)for p in sorted(target.rglob('*'))if p.is_file()}
    assert len(files)==24
    assert all(not any(v in (target/name).read_bytes() for v in (b'/data/',b'/home/',b'/data2/'))for name in files if name.endswith(('.md','.json')))
    write(WORK/'release-checksums.json',files)
    return target,files,expected


def publish():
    assert ModelScopeConfig.get_user_info()[0]==OWNER and REPO==OWNER+'/SidneyXie-pi05_robotwin-backup'
    target,files,expected=prepare()
    ls=listing()
    assert ls['model.safetensors']['Sha256']==PARENT
    card=fetch('README.md').decode()
    existing={k[len(SUB)+1:]:v['Sha256'] for k,v in ls.items()if k.startswith(SUB+'/')}
    assert all(files.get(k)==v for k,v in existing.items())
    if existing!=files or SUB not in card:
        root=WORK/'model'
        assert all(p.relative_to(root).as_posix().startswith(SUB+'/') or p==root/'README.md' for p in root.rglob('*') if p.is_file())
        if SUB not in card:
            card=card.rstrip()+f'\n- [抽屉 · 192/192 · 右手重开 27k]({LINK}) · 五份提示、三份续训父权重、逐局证据和三视角分镜。 [复现说明]({DOC})\n'
        assert hashlib.sha256(fetch('README.md')).hexdigest()==ls['README.md']['Sha256']
        (root/'README.md').write_text(card,encoding='utf8')
        HubApi(endpoint=HUB).upload_folder(repo_id=REPO,repo_type='model',folder_path=str(root),max_workers=2,
                   commit_message='Publish selected 27k drawer prompts, parents and 192 policy-input traces')
    ls=listing()
    assert SUB in fetch('README.md').decode()
    for name,h in files.items():
        key=SUB+'/'+name
        assert ls[key]['Sha256']==h,name
        dst=WORK/'readback'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.is_file() or digest(dst)!=h:
            with session.get(f'{URL}/resolve/master/{key}',stream=True,timeout=130) as r:
                r.raise_for_status()
                with dst.open('wb') as f:
                    for chunk in r.iter_content(1<<20):
                        f.write(chunk)
        assert digest(dst)==h,name
        print('verified',name,flush=True)
    verify(WORK/'readback',expected)
    receipt=dict(repo=REPO,url=LINK,revision=ls[SUB+'/size_slots.json']['Revision'],files=files,
          bytes=sum((target/k).stat().st_size for k in files),routes=ROUTES,tag=TAG,score=[192,192])
    write(ROOT/'public-joint-192.json',receipt)
    write(ROOT/'selected-release128.json',read(ROOT/'reopen113/early.json'))
    print('verified',LINK,receipt['revision'],receipt['bytes'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['publish']:
        publish()
    else:
        print('prepared',len(prepare()[1]))
