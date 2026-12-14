"""Publish data catalogues only. Checkpoints have their own, manually selected releases."""
from paired_runs_archive import *
from paired_runs_prompts import verify_published
import sys

def update_catalogue():
    docs=B/"rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/archive-261214"
    root=STAGE/"catalogue-update"
    dest=root/"experiments/catalogue"
    dest.mkdir(exist_ok=True,parents=True)
    weights=read(docs/"evaluated-weights.json")
    verify_published(weights,remote(OLD,"model"))
    for key in ("evaluations.csv","evaluated-weights.json"):
        shutil.copyfile(docs/key,dest/key)
    (root/"README.md").write_text(f"""# RoboTwin · 抽屉与尺寸排序实验档案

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
    import paired_runs_archive as common
    # Only metadata, separate from the active trace partitions.
    common._upload("catalogue-update","dataset",3)

def run():
    d=STAGE/'eval-index'
    d.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(STAGE/'drawer-evals/README.md',d/'README.md')
    shutil.copytree(STAGE/'catalogue',d/'experiments/catalogue',dirs_exist_ok=True)
    publish('eval-index','dataset',4)
    bundle=STAGE/'reports53.zip'
    assert digest(bundle)=='d1c63af96abcbf8b18366872e426505d64addafe767e95928810db700dcc39db'
    with zipfile.ZipFile(bundle)as z:
        assert len(z.namelist())==39 and not z.testzip()
        for p in z.namelist():assert Path(p).name==p and Path(p).suffix in ('.png','.html','.zip','.gz','.json')
    dest=STAGE/'reports'/'reports'
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(bundle,dest/'reports-261214.zip')
    put(dest/'files.json',[dict(path=p.filename,bytes=p.file_size)for p in z.infolist()])
    shutil.copytree(STAGE/'evidence-release/experiments',STAGE/'reports'/'experiments',dirs_exist_ok=True)
    publish('reports','dataset',6)

if __name__=='__main__':
    if '--update' in sys.argv:
        update_catalogue()
    else:
        run()
