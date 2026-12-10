"""Freeze the 50 training seeds that still pass, then consecutive fresh seeds after 50."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import zipfile
from size_official_cohort import (B,OUT,UPSTREAM,EVALUATION,TERMINAL,read,save,digest,
    protocol,freeze_manifest,load_rows,launch_batch,valid_training_language)
from size_review_official96 import REPLACEMENTS

NAME="train-origin192-v1"
BANK=B/f"public/size-{NAME}.json"
SOURCE=Path("/data2/chenyiteng/visual-steering-20261203/robotwin50/source_manifest.json")

def train_seeds():
    source=next(r for r in read(SOURCE)["sources"] if r["name"]=="blocks_ranking_size")
    with zipfile.ZipFile(source["native_archive"]) as z:
        seeds=list(map(int,z.read("aloha-agilex_clean_50/seed.txt").split()))
    if len(seeds)!=50 or seeds!=sorted(set(seeds)):raise ValueError("Invalid official seed list")
    return seeds

def verify(bank):
    if (bank["protocol"]!=NAME or len(set(bank["seeds"]))!=192 or
        digest(bank["by_seed"])!=bank["sha256"] or set(map(str,bank["seeds"]))!=set(bank["by_seed"])):
        raise ValueError("Invalid training-origin evaluation bank")
    if not all(row["text"] in bank["training"]["sentences"] and all(row["expert"].values())
               for row in bank["by_seed"].values()):raise ValueError("Invalid language or native receipt")

def ensure():
    if BANK.is_file():
        bank=read(BANK);verify(bank);return bank
    old=train_seeds()
    folder=EVALUATION/NAME
    args=SimpleNamespace(output_dir=folder,source_manifest=OUT/"marked/source_manifest.json",upstream=UPSTREAM,timeout=900)
    conf=protocol(args)
    conf.update(protocol=NAME,count=192,start_seed=old[0],training_seeds=old,
                seed_source="official clean archive seed.txt, then consecutive candidates above its maximum")
    if (folder/"protocol.json").exists() and read(folder/"protocol.json")!=conf:raise ValueError("Preflight protocol changed")
    save(folder/"protocol.json",conf)
    retries={}
    while True:
        receipts=load_rows(folder,conf);passed=[];rejected=[];missing=[]
        for seed in old+list(range(old[-1]+1,max(old[-1],max(receipts,default=0))+193)):
            r=receipts.get(seed,{})
            if r.get("status") not in TERMINAL:
                missing.append(seed)
                if len(missing)>=min(32,192-len(passed)):break
            elif r["status"]=="passed":passed.append(r)
            else:rejected.append(dict(seed=seed,status=r["status"]))
            if len(passed)==192:break
        if not missing and len(passed)==192:break
        for s in missing:
            retries[s]=retries.get(s,0)+1
            if retries[s]>3:raise RuntimeError(f"Official screening failed on candidate {s}")
        with ThreadPoolExecutor(8) as pool:
            futures=[pool.submit(launch_batch,5+i%2,missing[i::8],args,conf) for i in range(8) if missing[i::8]]
            for future in futures:future.result()
    bank=freeze_manifest(passed,rejected,conf,folder/"initial-language.json")
    for r in passed:
        e=bank["by_seed"][str(r["seed"])];valid=valid_training_language(r["episode_info"],conf)
        text=REPLACEMENTS.get(e["text"],e["text"])
        if text not in valid or valid!=r["valid_training_sentences"]:raise ValueError(r["seed"])
        e.update(text=text,template=valid[text],training_episodes=conf["training"]["sentences"][text])
    bank.update(protocol=NAME,sha256=digest(bank["by_seed"]),training_seeds=old,
                training_scene_overlap=sorted(set(old)&set(bank["seeds"])))
    verify(bank);save(BANK,bank);return bank
