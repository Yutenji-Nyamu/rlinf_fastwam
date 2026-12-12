"""Publish the four original prompt tables for the selected 138/192 sorting run."""
from pathlib import Path
import hashlib, json, shutil
import requests
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B, HUB, OWNER, digest, write

REPO=OWNER+'/SidneyXie-pi05_robotwin-backup'
SUB='prompts/blocks_ranking_size/slot2-final'
root=B/'size-ranking-1207/cabinet-priority/slot2-backup'
read=lambda p:json.loads(p.read_bytes())

def main():
    import torch
    api=HubApi(endpoint=HUB)
    assert ModelScopeConfig.get_user_info()[0]==OWNER
    root.mkdir(parents=True,exist_ok=True)
    ev=Path('/data2/chenyiteng/results/size-ranking-1207/evaluation96/slot2-privileged-final-train-origin192-v1/formal/A')
    score=read(ev/'summary.json')
    assert (score['n'],score['success'])==(192,138)
    spec=read(Path(score['checkpoint'])/'size_slots.json')
    base=spec['base_model']
    spec['base_model']='./base'
    tables={}
    for key,entry in spec['tables'].items():
        src=Path(entry['checkpoint'])
        meta=read(src/'size_policy.json')
        assert meta['base_model']==base and meta['rows']==256
        dst=root/key
        dst.mkdir(exist_ok=True)
        entry['checkpoint']=key
        meta['base_model']='./base'
        write(dst/'size_policy.json',meta)
        shutil.copyfile(src/'size_prompt.pt',dst/'size_prompt.pt')
        assert digest(src/'size_prompt.pt')==digest(dst/'size_prompt.pt')
        data=torch.load(dst/'size_prompt.pt',weights_only=True,map_location='cpu')
        tables[key]=data
    assert all(torch.equal(d['task'][f],tables['task']['task'][f]) for d in tables.values() for f in ('vision','action'))
    assert spec['steps']==dict(small=40000,middle=30000,large=30000)
    write(root/'size_slots.json',spec)
    wins={str(read(f)['seed']):read(f)['native_success'] for f in ev.glob('seed-*/result.json')}
    assert len(wins)==192 and sum(wins.values())==138
    write(root/'evaluation.json',dict(task='blocks_ranking_size',success=138,n=192,sha256=score['language_protocol'],outcomes=wins))
    (root/'README.md').write_text("""# 尺寸排序 · 槽 2 最终组合

原始基座为本仓库根目录的 [SidneyXie π0.5](https://huggingface.co/SidneyXie) 多任务模型。这里备份的是实测提示表和调度配置。槽 1 为 256 行 AdamW 50k，槽 2 分别使用小块 40k、中块 30k、大块 30k。每份子任务文件还包含训练时冻结的同一份槽 1。

在固定的 192 个训练种子起步场景中原生成功 138 次。特权阶段切换，未使用 RPent 纠正。每次按 [当前子任务, task] 同时加载两份双端提示。完成的块移出目标时允许回退。

[代码与运行环境](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202)。
沿用基座推理环境，进入下载的本目录，将 ./base 指向本地的 Sidney π0.5 转换目录，使用 training/size_prompts.py 的 load_slot_bank(model, folder, spec) 加载 size_slots.json。评测入口 ops/size_eval_episode.py 使用 --checkpoint 指向本目录，按 inference/size_privileged_slots.py 的 ReversiblePlacementSlots 选择子任务。必须使用该调度和固定场景协议才能复核这项结果。
""",encoding='utf8')
    files={str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file() and not f.name.startswith('.')}
    print('prepared',files,flush=True)
    api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(root),path_in_repo=SUB,max_workers=4,commit_message='Archive final sorting task and three subtask soft prompts (138/192)')
    session=requests.Session()
    session.trust_env=False
    for key,sha in files.items():
        r=session.get(HUB+'/models/'+REPO+'/resolve/master/'+SUB+'/'+key,timeout=120)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==sha,key
    write(B/'public/slot2-final-ms.json',dict(repo=REPO,path=SUB,files=files,bytes=sum((root/k).stat().st_size for k in files),verified=True,success=138,n=192))
    print('verified',len(files))

if __name__=='__main__':main()
