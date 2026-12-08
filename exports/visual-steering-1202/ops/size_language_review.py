"""Display the original words beside the three real grasps, without changing the data or evaluation."""
from collections import Counter
from html import escape
from io import BytesIO
import json
import re
import zipfile

import h5py

from size_runtime import B, OUT, LANGUAGE_BANK
from size_subtask_gallery import photo


def read(path):
    return json.loads(path.read_bytes())


def template(text):
    return re.sub(r"\b(?:right|left) arm\b", "[arm]", text)


def main():
    base = B / "results"
    episodes = read(base/"size-language-audit.json")["episodes"]
    formal = read(LANGUAGE_BANK)["by_seed"]
    training = {row["text"] for row in episodes}
    evaluation = {r["text"] for r in formal.values()}
    templates = {template(s) for s in training}
    arms = {"left":"左手","right":"右手"}
    names = {"small":"小块","middle":"中块","large":"大块"}
    conflicts = [row for row in episodes if row["meaning"] == "explicit_large_first_execution"]
    all_segments = read(OUT/"size-official-subtasks.json")["episodes"]
    src = next(row for row in read(OUT/"marked/source_manifest.json")["sources"] if row["name"]=="blocks_ranking_size")
    groups = Counter("exact" if v["text"] in training else ("same_phrase_different_arms" if template(v["text"]) in templates else "other_official_template") for v in formal.values())
    stats = dict(train_sentences=len(training), eval_sentences=len(evaluation), shared_sentences=len(training&evaluation),
                 train_only=len(training-evaluation), eval_only=len(evaluation-training), eval96=dict(groups),
                 training_templates=len(templates), evaluation_templates=len({template(s) for s in evaluation}),
                 common_templates=len(templates & {template(s) for s in evaluation}), cases=[])
    cards = []
    with zipfile.ZipFile(src["native_archive"]) as archive:
        seedfile = next(n for n in archive.namelist() if n.endswith("/seed.txt"))
        seeds = list(map(int,archive.read(seedfile).split()))
        for row in conflicts:
            ep = row["episode"]
            data = next(x for x in all_segments if x["episode"]==ep)
            events = data["physical_events"]
            assert [e["object"] for e in events] == row["stage_order"] == ["small","middle","large"]
            images, frames = [], []
            with h5py.File(BytesIO(archive.read(src["native_file_template"].format(episode_index=ep)))) as file:
                rgb = file["observation/head_camera/rgb"]
                for order, e in enumerate(events, 1):
                    f = e["grasp_native"] + min(12,(e["release_native"]-e["grasp_native"])//3)
                    caption = f'第 {order} 次抓取 · {arms[e["arm"]]}{names[e["object"]]}'
                    frames.append(dict(frame=f,object=e["object"],arm=e["arm"],grasp=e["grasp_native"],release=e["release_native"]))
                    images.append((caption,f,photo(rgb[f])))
                images.append(("完成排列",len(rgb)-1,photo(rgb[-1])))
            sensitive = row["text"].startswith("Set large block first")
            note = ("first、second、third 配合 ordered at the center，也可理解为最终摆放次序。" if sensitive else "句中明确出现动作先后，与实际操作顺序相反。")
            stats["cases"].append(dict(episode=ep,seed=seeds[ep],sentence=row["text"],interpretation=note,grasps=frames,final_frame=images[-1][1]))
            figures = "".join(f'<figure><img width="320" height="240" src="{img}" alt="{caption}"><figcaption>{caption} · 帧 {f}</figcaption></figure>' for caption,f,img in images)
            cards.append(f'<section id="ep-{ep}"><h2>轨迹 {ep} <small>种子 {seeds[ep]}</small></h2><p lang="en">{escape(row["text"])}</p><p>{note}</p><div class="photos">{figures}</div></section>')
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>尺寸排序 · 五条指令与动作</title><style>*{box-sizing:border-box}body{max-width:1440px;margin:auto;padding:18px 24px;background:#f6f8f8;color:#172a30;font:16px/1.5 system-ui,sans-serif}h1{font-size:25px}h2{font-size:19px}p,h2{margin:5px 0}small,figcaption{color:#42585b}section{border-top:1px solid #b4c6c5;padding:18px 0}.photos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:5px 0}img{display:block;width:100%;height:auto;border-radius:4px}small{font-weight:400}@media(max-width:720px){.photos{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<h1>尺寸排序 · 五条官方示教的指令和实际动作</h1><p>每行按时间排列。前三张取自抓稳后、松手前，末图为该条官方示教的最终画面。轨迹号从 0 开始。</p>"""
    (base/"size-five-instructions.html").write_text(page+"".join(cards)+"</html>",encoding="utf8")
    (base/"size-sentence-comparison.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    print({k:v for k,v in stats.items() if k!="cases"},[c["episode"] for c in stats["cases"]])


if __name__ == "__main__":
    main()
