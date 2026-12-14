"""Publish only the two LeRobot sources and the three views used for drawer regrasp."""
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from modelscope_archive import B, OWNER, RELEASE, HUB, digest, write, place, upload_verify
from publish_size_subtasks import portable_parquet, VIEW_COLUMNS

REPO = OWNER + "/RoboTwin-Put-Object-Cabinet-Regrasp-261214"
STAGE = RELEASE / "put-object-cabinet-regrasp-261214"
WORK = B / "size-ranking-1207/cabinet-priority/regrasp-v1"
MODEL = f"{HUB}/models/{OWNER}/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/regrasp-256-adamw-step27000"
GIT = "https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202"

def read(p):
    return json.loads(p.read_bytes())

def prepare():
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    data = read(WORK / "manifest.json")
    assert set(data) == {"raw","critical","recovery"}
    assert [r["scene"] for r in data["critical"]] == [r["scene"] for r in data["raw"]]
    assert [len(data[k]) for k in ("raw","critical","recovery")] == [50,50,8]
    expected = dict(raw=13460,critical=3125,recovery=1406)
    assert {k:sum(j-i for r in rows for i,j in r["spans"]) for k,rows in data.items()} == expected
    archived = RELEASE / "put-object-cabinet-subtasks-v2"
    provenance = read(archived / "provenance.json")
    provenance.pop("segments")
    assert provenance["task"] == "put_object_cabinet"
    write(STAGE/"provenance.json",dict(expert=provenance,sampler=dict(raw=1,critical=2,recovery=3),
        valid_starts=expected, recovery_episodes=8, recovery_frames=2734, horizon=50,
        recovery_sources=[int(r["scene"].split("-")[-1]) for r in data["recovery"]]))
    place(archived/"LICENSE",STAGE/"LICENSE")
    for view,n,total in (("raw",50,13460),("recovery",8,2734)):
        root = Path(data[view][0]["root"])
        dest = STAGE/view
        for name in ("episodes.jsonl","episodes_stats.jsonl","info.json","tasks.jsonl"):
            place(root/"meta"/name,dest/"meta"/name)
        episodes=[json.loads(line) for line in (root/"meta/episodes.jsonl").read_bytes().splitlines()]
        assert len(episodes)==n and sum(r["length"] for r in episodes)==total
        pos=0
        for i,ep in enumerate(episodes):
            for key in (("raw","critical") if view=="raw" else ("recovery",)):
                row=data[key][i]
                assert Path(row["root"])==root and row["offset"]==pos and ep["episode_index"]==i
                assert all(0<=a<b<=ep["length"] for a,b in row["spans"])
                row["root"]=view
            pos+=ep["length"]
            if view=="recovery":
                name=f"annotations/episode_{i:06d}.json"
                ann=read(root/name)
                row=data[view][i]
                assert row["scene"]==f"regrasp-{ann['seed']}" and ann["success"] and ann["spans"]==row["spans"]
                assert ann["stop"]==ep["length"] and ann["prefix"]==row["spans"][0][0]
                write(dest/name,{k:v for k,v in ann.items() if k!="source"})
        def pack(i):
            rel=f"data/chunk-000/episode_{i:06d}.parquet"
            original=portable_parquet(root/rel,dest/rel,root)
            saved=pq.ParquetFile(dest/rel).read()
            assert len(saved)==episodes[i]["length"] and saved.select(original.column_names).equals(original)
            for col in VIEW_COLUMNS:
                assert pc.min(pc.binary_length(pc.struct_field(saved[col],"bytes"))).as_py()>0
                assert pc.struct_field(saved[col],"bytes").null_count==0
                assert all(not p or not Path(p).is_absolute() for p in pc.struct_field(saved[col],"path").to_pylist())
            return len(saved)
        with ThreadPoolExecutor(3) as pool:
            assert sum(pool.map(pack,range(n)))==total
        print("packed",view,n,total,flush=True)
    write(STAGE/"manifest.json",data)
    place(B/"data/read_cabinet_regrasp.py",STAGE/"read_cabinet_regrasp.py")
    (STAGE/"README.md").write_text(f"""---
license: mit
tags:
- RoboTwin
- robotics
- pi05
---
# 放物品进抽屉 · 首抓失败恢复 · 261214

[双提示 50k + 27k]({MODEL}) 使用的三池快照。由 [RoboTwin 2.0 官方 clean 示教](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 和本项目仿真回放组成。原始版本、文件与校验值见 provenance.json。

| 训练池 | 内容 | 有效窗口起点 | 抽样权重 |
|---|---|---:|---:|
| raw | 50 条完整专家示教 | 13,460 | 1 |
| critical | 同一批示教里接近、夹持与抬起的选段，共用 raw 文件 | 3,125 | 2 |
| recovery | 8 条完整成功轨迹，共 2,734 帧，只监督接手至抬升段 | 1,406 | 3 |

每条轨迹有三相机图、状态、动作与指令。区间采用左闭右开，起点按轨迹内帧号计算。先按权重选池，池内等概率选轨迹，再等概率选有效帧。连续三次 B32 更新抽到 16、32、48 个窗口。窗口最长 50 步，跨界动作不计损失。
恢复轨迹含策略失败前段和教师完整后段。annotations 给出接手点和实际动作阶段。种子 1242 的教师从第 50 步接手，监督 [50,262)，成功结束于 310 步。8 个恢复来源均在固定 192 局评测表中。

运行 `python read_cabinet_regrasp.py` 读取三池并输出可用于本地训练的 windows.json。仅生成路径索引，不复制图像。三路图片均内嵌于 Parquet。
[抽样代码]({GIT}/training/size_pools.py) · [教师]({GIT}/ops/cabinet_regrasp_teacher.py) · [切分]({GIT}/ops/cabinet_regrasp_pack.py) · [触发与交还]({GIT}/inference/cabinet_regrasp_slots.py)
""",encoding="utf8")
    files=sorted(p for p in STAGE.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    for p in files:
        if p.suffix in (".json",".jsonl",".md",".py"):
            assert not any(s in p.read_bytes() for s in (b"/data/",b"/home/",b"/data2/",b"chenyiteng")),p.name
    assert len(list(STAGE.rglob("*.parquet")))==58 and len(files)==79,len(files)
    (STAGE/"SHA256SUMS").write_text("".join(digest(p)+"  "+p.relative_to(STAGE).as_posix()+"\n" for p in files))
    print("ready",len(files)+1,sum(p.stat().st_size for p in files),flush=True)

if __name__=="__main__":
    prepare()
    receipt=upload_verify(STAGE,REPO,"dataset","MIT","Archive drawer clean demos, critical windows and eight full recoveries","manifest.json",workers=8)
    write(WORK/"public-pools-261214.json",receipt)
    print("public",json.dumps(receipt),flush=True)
