"""Export recorded policy inputs, simulation scores, decisions and batch composition."""
from paired_runs_archive import *
from concurrent.futures import ThreadPoolExecutor

def runs():
    for name,d,s in evaluations():
        yield ("drawer" if name.startswith('cabinet-') else 'sorting' if s['n']==192 else 'legacy'),name,d,s
    for f in sorted(EV.glob("raw-step-*/dev/A/summary.json")):
        yield 'dev',f.parts[-4]+'-dev-A',f.parent,read(f)

def bundle(item):
    split,name,d,s=item
    output=STAGE/(split+'-evals')/'traces'/split/name
    output.mkdir(exist_ok=True,parents=True)
    seeds=sorted(d.glob("seed-*/result.json"),key=lambda x:int(x.parent.name[5:]))
    assert len(seeds)==s['n'] and sum(int(read(f)['native_success']) for f in seeds)==s['success'],name
    put(output/'summary.json',s)
    def add(archive,f,arc):
        if f.suffix=='.jsonl':
            buf=b''.join(encode(json.loads(line)) for line in f.read_bytes().splitlines() if line.strip())
            archive.writestr(arc,buf,compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
        elif f.suffix=='.json':
            archive.writestr(arc,encode(read(f)),compress_type=zipfile.ZIP_DEFLATED,compresslevel=2)
        elif f.suffix in ('.npz','.zip','.png'):
            if f.suffix=='.zip':
                with zipfile.ZipFile(f)as z:
                    assert all(re.fullmatch(r'\d+/(?:head|left_wrist|right_wrist)\.png',i)for i in z.namelist())
            archive.write(f,arc)
        else:raise ValueError(f.name)
    with zipfile.ZipFile(output/'batching.zip','w')as meta:
        for f in sorted([*d.glob('wave-*.json'),*d.glob('batches-*.jsonl')]):
            add(meta,f,f.name)
    entries=[]
    group=None
    try:
        for end in seeds:
            ep=end.parent
            record=read(end)
            if group is None or group.fp.tell()>=120<<20:
                if group:group.close()
                path=output/(ep.name+'.zip')
                group=zipfile.ZipFile(path,'w',zipfile.ZIP_STORED)
            row={'part':path.name,**record,'policy_frames':0,'images_dense':False}
            for f in sorted(ep.iterdir()):
                if not re.fullmatch(r'(?:(?:initial|final|alarm-\d+)\.png|(?:initial|result|slot-events|interventions)\.json|(?:chunks|monitor)\.jsonl|(?:input-\d+|observer-\d+|scorer)\.npz|observations\.zip)',f.name):continue
                add(group,f,ep.name+'/'+f.name)
                if f.name.startswith("input-"):row["policy_frames"]+=1
                if f.name=='observations.zip':row["images_dense"]=True
            entries.append(row)
    finally:
        if group:group.close()
    assert len({r['seed']for r in entries})==s['n']
    put(output/'seeds.json',entries)
    print("PACK",name,len(entries),sum(r['policy_frames']for r in entries),flush=True)
    return dict(split=split,run=name,episodes=len(entries),success=s['success'],
                policy_frames=sum(r['policy_frames']for r in entries),dense=sum(r['images_dense']for r in entries))

def main():
    todo=list(runs())
    for split in ('drawer','sorting','legacy','dev'):
        part=split+'-evals'
        if (RECORD/'receipts'/(part+".json")).is_file():continue
        with ThreadPoolExecutor(5) as pool:
            index=list(pool.map(bundle,[t for t in todo if t[0]==split]))
        assert index
        put(STAGE/part/'traces'/split/'index.json',index)
        if split=='drawer':
            (STAGE/part/'README.md').write_text(f"""# RoboTwin · 抽屉与尺寸排序实验档案

[项目和执行代码]({GIT}) · [原始多任务基座与选中策略]({HUB}/models/{OLD})

权重仅发布明确选定的版本。成绩表中 server-only 表示该次评测所用权重仅留在服务器。数据归档不包含训练断点。

2026-12-14 快照。37 组正式评测共 6,048 局。另收 4 组早期开发集，单独列出。各批次的种子、指令、动作噪声、并发和提示调度请以对应记录为准。原始 π0.5 来自 SidneyXie，仿真任务来自 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)。

|目录|含义|
|---|---|
|traces/drawer|抽屉 7 组，每组 192 局|
|traces/sorting|方块排序 19 组，每组 192 局|
|traces/legacy|早期 96 局协议，含裸跑与 RPent|
|traces/dev|开发对照，不计入正式总数|

每个目录先看 index.json。进入某次评测，seeds.json 中 part 对应压缩包名称。下载该 ZIP，按 seed-编号 读取初末画面、原始策略输入 input、逐次指令与动作块记录 chunks、仿真状态 scorer、结果 result。batching.zip 记录实际批量。只有 images_dense 为真的记录含 observations.zip。不同协议不能直接合计为成功率。推理使用固定种子，同一输入的动态批量可能不同。JSON 中的机器路径改为可移植的符号名。
""",encoding="utf8")
        publish(part,'dataset',workers=18)
if __name__=='__main__':main()
