"""Prepare one reproducible official seen instruction per paired evaluation scene."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
from size_runtime import B, OUT, EVALUATION, TASK, LANGUAGE_BANK

UPSTREAM=Path("/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support")
GEN=UPSTREAM/"description/utils/generate_episode_instructions.py"
TEMPLATES=UPSTREAM/f"description/task_instruction/{TASK}.json"
NAMES=("large","middle","small")

def read(path):
    return json.loads(path.read_bytes())

def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(".partial")
    pending.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    pending.replace(path)

def ordered_language(sentence):
    s=sentence.lower()
    if (" sequentially" in s or re.search(r"(large block first|large block, place it, then|medium block, then small block|large block first, medium block next)",s)):
        return "explicit_large_first_execution"
    if "largest first" in s or " in order" in s:return "order_wording_can_refer_to_layout"
    return "layout_or_task_goal"

def bindings(arms):
    return {"{A}":"large block","{B}":"medium block","{C}":"small block",
            **dict(zip(("{a}","{b}","{c}"),arms,strict=True))}

def generate():
    spec=importlib.util.spec_from_file_location("robotwin_episode_language",GEN)
    src=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    bank=read(TEMPLATES)
    def valid_seen(params):
        return {src.replace_placeholders(t,params,random.Random(0)):t
                for t in src.filter_instructions(bank["seen"],params,random.Random(0))}
    raw=next(row for row in read(OUT/"marked/source_manifest.json")["sources"] if row["name"]==TASK)
    episodes={r["episode_index"]:r["tasks"][0] for line in (Path(raw["canonical_root"])/"meta/episodes.jsonl").read_text().splitlines() if (r:=json.loads(line))}
    checks=[]
    for row in read(OUT/"size-official-subtasks.json")["episodes"]:
        i=row["episode"];spans=row["visual_spans"]
        hands={s["object"]:s["arm"] for s in spans}
        sent=episodes[i]
        actual=[hands[k] for k in NAMES]
        mentioned=re.findall(r"the (left|right) arm",sent)
        checks.append(dict(episode=i,text=sent,stage_order=[s["object"] for s in spans],actual_arms=actual,
                           stated_arms=mentioned,arms_match=(actual==mentioned) if mentioned else None,
                           official_seen=sent in valid_seen(bindings(actual)),meaning=ordered_language(sent)))
    assert len(checks)==50 and len({r["text"] for r in checks})==33
    audited=dict(episodes=checks,distinct=len({r["text"] for r in checks}),meaning=dict(Counter(r["meaning"] for r in checks)),
                 arm_worded=sum(bool(r["stated_arms"]) for r in checks),arm_mismatch=sum(r["arms_match"] is False for r in checks),
                 in_seen=sum(r["official_seen"] for r in checks))
    write(B/"results/size-language-audit.json",audited)
    rows={}
    seeds=read(EVALUATION/"seeds-formal-sorting.json")["seeds"]
    assert len(set(seeds))==96
    for seed in seeds:
        scene=EVALUATION/"base/formal/A"/f"seed-{seed}"/"initial.json"
        xyz=read(scene)["xyz"]
        arms=["left" if p[0]<0 else "right" for p in xyz]
        params=bindings(arms)
        # Use isolated RNGs. Evaluation workers only read the resulting text.
        candidates=src.generate_episode_descriptions(TASK,[params],100,seed=seed)[0]["seen"]
        sentence=random.Random(f"robotwin-clean-seen-v2/{seed}").choice(candidates)
        template=valid_seen(params)[sentence]
        rows[str(seed)]=dict(text=sentence,template=template,arms=arms,meaning=ordered_language(sentence))
    metadata=dict(task=TASK,setting="demo_clean",split="seen",generator_sha256=hashlib.sha256(GEN.read_bytes()).hexdigest(),
                  templates_sha256=hashlib.sha256(TEMPLATES.read_bytes()).hexdigest(),seed_count=len(rows),
                  unique_templates=len({r["template"] for r in rows.values()}),unique_sentences=len({r["text"] for r in rows.values()}),
                  training_sentence_overlap=sum(r["text"] in set(episodes.values()) for r in rows.values()))
    data=dict(**metadata,by_seed=rows)
    data["sha256"]=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    if LANGUAGE_BANK.exists() and read(LANGUAGE_BANK)!=data:
        raise ValueError("A different official language bank already exists for this protocol")
    write(LANGUAGE_BANK,data)
    print(json.dumps({**metadata,"sha256":data["sha256"],"training":{k:v for k,v in audited.items() if k!="episodes"}}))
if __name__=="__main__":
    generate()
