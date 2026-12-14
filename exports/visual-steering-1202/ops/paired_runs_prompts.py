"""Lossless prompt snapshots, optimizer state, and policy folders for completed evaluations."""
from paired_runs_archive import *
import io

def ready():
    root=STAGE/"prompts"
    index={}
    aliases={}
    inventory={}
    for key,job in jobs():
        cs=checkpoints(job)
        if not cs or not (cs[-1][1]/'size_prompt.pt').is_file():continue
        dest=root/"training"/key/job.name
        dest.mkdir(parents=True,exist_ok=True)
        group=None
        try:
            for step,d in cs:
                policy=read(d/"size_policy.json")
                assert policy["kind"]=="prompt" and policy["step"]==step==read(d/"size_complete.json")["step"]
                policy["base_model"]="native"
                if group is None or group.fp.tell()>=120<<20:
                    if group:group.close()
                    path=dest/f"from-{step:05d}.zip"
                    group=zipfile.ZipFile(path,"w",compression=zipfile.ZIP_STORED)
                row=dict(job=job.name,step=step,zip=path.relative_to(root).as_posix(),name=d.name)
                for f in ["size_prompt.pt","prompt-rank-0.pt","prompt-rank-1.pt"]:
                    buf=(d/f).read_bytes()
                    with zipfile.ZipFile(io.BytesIO(buf))as z:
                        check(z.read(next(i for i in z.namelist() if i.endswith("/data.pkl"))))
                    group.writestr(d.name+"/"+f,buf)
                    row[f]=hashlib.sha256(buf).hexdigest()
                group.writestr(d.name+"/size_policy.json",encode(policy))
                group.writestr(d.name+"/size_complete.json",encode(read(d/"size_complete.json")))
                index.setdefault(key,{}).setdefault(job.name,[]).append(row)
                aliases[row["size_prompt.pt"]]=row
        finally:
            if group:group.close()
        print("PACK",key,job.name,len(cs),flush=True)
    exported=[]
    for key,job in jobs():
        existing={r["step"]for r in index.get(key,{}).get(job.name,[])}
        for f in sorted(job.glob('evaluation-weights/global_step_*/size_prompt.pt')):
            meta=read(f.parent/'size_policy.json')
            if meta['step'] in existing:continue
            with zipfile.ZipFile(f) as z:
                check(z.read(next(i for i in z.namelist()if i.endswith("/data.pkl"))))
            dest=root/'inference-only'/key/job.name/f.parent.name
            meta["base_model"]="native"
            put(dest/'size_policy.json',meta)
            shutil.copyfile(f,dest/f.name)
            exported.append(dict(folder=dest.relative_to(root).as_posix(),step=meta["step"],sha256=digest(f)))
    put(root/"inference-only.json",exported)
    def deploy(d,dest):
        p=d/'size_prompt.pt'
        h=digest(p)
        ref=aliases.get(h)
        meta=read(d/'size_policy.json')
        assert ref and ref["step"]==meta["step"],(p,h)
        meta["base_model"]="native"
        put(dest/'size_policy.json',meta)
        shutil.copyfile(p,dest/p.name)
        return dict(job=ref['job'],step=ref['step'],sha256=h)
    for name,folder,result in evaluations():
        d=Path(result['checkpoint'])
        rec=dict(n=result['n'],success=result['success'],protocol=result.get('language_protocol'))
        if (d/'size_slots.json').exists():
            spec=read(d/'size_slots.json')
            target=root/'evaluated'/name
            rec["tables"]={}
            for k,ref in spec['tables'].items():
                assert k in ('regrasp','task','subtask_large','subtask_middle','subtask_small')
                rec["tables"][k]=deploy(d/ref['checkpoint'],target/k)
                ref['checkpoint']=k
            spec['base_model']='native'
            put(target/'size_slots.json',spec)
            rec["path"]=target.relative_to(root).as_posix()
        elif (d/'size_prompt.pt').exists():
            alias=aliases[digest(d/'size_prompt.pt')]
            task='drawer'if name.startswith('cabinet-') else 'sorting'
            target=root/'evaluated'/task/alias["job"]/str(alias["step"])
            rec.update(deploy(d,target))
            rec["path"]=target.relative_to(root).as_posix()
        elif (d/"size_policy.json").exists():
            rec["action_expert_step"]=read(d/"size_policy.json")["step"]
        else:
            assert d.name.startswith("sidney-pi05")
            rec["base"]=OLD
        inventory[name]=rec
    assert len(inventory)==37
    put(root/"evaluation-map.json",inventory)
    put(root/"checkpoints.json",index)
    count=sum(len(v) for d in index.values()for v in d.values())
    (root/"README.md").write_text(f"""---
tags:
- RoboTwin
- pi05
---
# RoboTwin · 抽屉与方块排序 · 2026-12-14

本项目训练权重的阶段快照。原始多任务 π0.5 来自 [SidneyXie](https://huggingface.co/SidneyXie/pi05_robotwin)。[原版权重和已选组合]({HUB}/models/{OLD}) · [项目代码与实验索引]({GIT}/docs/rpent_robotwin_pi05/visual_steering_20261202/00_INDEX.md) · [配对评测数据]({HUB}/datasets/{DATA})

- evaluation-map.json 把 37 组已完成正式评测映射到权重和协议。evaluated 下可直接读取软提示，用 size_slots.json 的组合必须配套同一调度器。运行时将工作目录中的 native 指向本地已转换的原始基座，或统一替换各元数据的 base_model。[提示加载器]({GIT}/exports/visual-steering-1202/training/size_prompts.py)
- training 下为 {count} 个已完成软提示存档，含图文端与动作端提示、两卡优化器、调度和随机状态。按 checkpoints.json 的 zip 及 name 定位，解压后可核对三个文件各自的 SHA-256。抽屉重抓续训截到 {CUT:,} 步。另有 {len(exported)} 份仅推理存档见 inference-only.json。包含运行中的阶段和短测，逐档成绩以 evaluation-map.json 为准。
- 抽屉重抓 27k 配合整任务 50k 的成功数为 182/192。评测表包含八条恢复示范的来源种子。不同评测协议单列。

## 提示目录

|任务|作业|存档数|末步|
|---|---|---:|---:|
"""+"".join(f"|{key}|{job}|{len(v)}|{v[-1]['step']}|\n"for key,d in index.items() for job,v in d.items()),encoding="utf8")
    print('INDEX',count,len(inventory),flush=True)
if __name__=="__main__":
    ready()
    publish("prompts",workers=18)
