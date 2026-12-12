"""Standalone public drawer demonstrations. No simulator cache or local path is exported."""
from pathlib import Path
import json, sys, importlib.util
from concurrent.futures import ThreadPoolExecutor
from modelscope_archive import B,OWNER,RELEASE,place,digest,write,upload_verify
from publish_size_subtasks import portable_parquet
from cabinet_experiment import DATA,TASK,read

REPO=f"{OWNER}/RoboTwin-Put-Object-Cabinet-Subtasks"
STAGE=RELEASE/'put-object-cabinet-subtasks-v2'
WORK=B/"size-ranking-1207/cabinet-priority"
CARD="""---
license: mit
tags:
- RoboTwin
- robotics
- pi05
---
# 打开抽屉并放入物品 · 50 条官方 clean 示教与 150 段

来源为 [TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)，任务 [put_object_cabinet](https://robotwin-platform.github.io/doc/tasks/put_object_cabinet.html)。官方原始作品归原作者。本仓库提供派生的动作分段、标记和读取代码。出处与校验值在 provenance.json。

raw 与 marked 各自能完整读取同一组 13,460 帧。原图版保留官方任务句。标记版在头图补充操作臂颜色、圆点和十字，附当前细指令。腕图、状态、动作、帧序号保持一致。目标取自专家实际操作轨迹，训练用标签包含未来的操作点。推理时只能用当时可获得的观测或另行标注的仿真特权。

segments.jsonl 每行是一段，使用从零开始的左闭右开区间。grasp 到物品手闭合，open 包括对侧手抓住把手并向外移动 14.5 cm，place 包括抬起、移入与松手。labels 下每条示教逐帧给出阶段、指令和原图像素点。左手洋红，右手青色。越界点使用边缘方向提示。

v2 把手点按这批 ALOHA clean 轨迹的右夹爪与把手中心偏移还原，拉动目标沿滑轨向外 16 cm。该几何标定仅用于这批示教。在线调用仿真 API 取得实际把手中心。

安装 numpy、pyarrow、pillow 后，在下载目录执行：

```sh
python read_cabinet_subtask.py --episode 0 --phase open --view marked
```

读取器把动作窗口限制在当前阶段内，最多取 50 步。[分段和推理代码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202)。
"""

def prepare():
    src=next(s for s in read(DATA/"source_manifest.json")["sources"] if s["name"]==TASK)
    raw=Path(src["canonical_root"])
    marked=WORK/"aligned-v2"
    audit=read(B/"public/cabinet-audit-1212.json")
    assert audit["mark_version"]=="handle-center-v2" and len(audit["rows"])==50 and audit["frames"]==13460
    STAGE.mkdir(exist_ok=True,parents=True)
    for view,root in (("raw",raw),("marked",marked)):
        for f in (root/"meta").glob("*.json*"):place(f,STAGE/view/"meta"/f.name)
    def pack(ep):
        n=ep["episode"]
        rel=f"data/chunk-000/episode_{n:06}.parquet"
        orig=portable_parquet(raw/rel,STAGE/"raw"/rel,raw)
        anno=portable_parquet(marked/rel,STAGE/"marked"/rel,marked)
        assert orig.equals(anno) and len(orig)==ep["frames"]
        place(marked/f"labels/episode_{n:06}.jsonl",STAGE/f"labels/episode_{n:06}.jsonl")
        return [dict(episode=n,seed=ep["seed"],arm=ep["arm"],raw="raw/"+rel,marked="marked/"+rel,**seg) for seg in ep["segments"]]
    with ThreadPoolExecutor(3) as pool:
        rows=[seg for parts in pool.map(pack,audit["rows"]) for seg in parts]
    assert len(rows)==150 and sum(r['stop']-r['start'] for r in rows)==13460
    (STAGE/"segments.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    source=src['provenance']
    write(STAGE/"provenance.json",dict(task=TASK,official="TianxingChen/RoboTwin2.0",revision=source["revision"],
          filename=source["filename"],archive_sha256=source["expected_lfs_sha256"],episodes=50,segments=150,frames=13460))
    write(STAGE/"boundary-audit.json",audit)
    place(RELEASE/"modelscope-expert-v011/LICENSE",STAGE/"LICENSE")
    place(B/"data/read_cabinet_subtask.py",STAGE/"read_cabinet_subtask.py")
    (STAGE/"README.md").write_text(CARD,encoding="utf8")
    spec=importlib.util.spec_from_file_location("reader",STAGE/"read_cabinet_subtask.py")
    reader=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    for n in (0,25,49):
        for r in rows[n*3:n*3+3]:
            for view in ("raw","marked"):
                sample=reader.read_window(STAGE,n,r["phase"],r["stop"]-r["start"]-1,view)
                assert sample["actions"].shape==(1,14) and len(sample["images"])==3
    paths=[f for f in sorted(STAGE.rglob("*")) if f.is_file() and f.name!="SHA256SUMS"]
    (STAGE/"SHA256SUMS").write_text("".join(digest(f)+"  "+f.relative_to(STAGE).as_posix()+"\n" for f in paths))
    print("ready",len(paths)+1,sum(f.stat().st_size for f in paths),flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["publish"]:
        receipt=upload_verify(STAGE,REPO,"dataset","MIT","Align drawer handle and pull cues with online geometry","segments.jsonl",workers=48)
        write(B/"public/cabinet-subtasks-v2-ms.json",dict(**receipt,episodes=50,frames=13460,segments=150))
        print(receipt,flush=True)
    else:prepare()
