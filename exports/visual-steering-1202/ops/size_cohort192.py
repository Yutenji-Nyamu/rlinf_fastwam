"""Extend the reviewed 96 rows with consecutive native expert receipts and freeze the result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from size_official_cohort import (B, OUT, UPSTREAM, EVALUATION, LABEL, TERMINAL, contiguous_selection,
    digest, freeze_manifest, launch_batch, load_rows, protocol, read, save, valid_training_language)
from size_review_official96 import REPLACEMENTS

NAME = "official192-training-seen-v1"
OLD = B/"public/size-official96-training-seen-v2.json"
BANK = B/f"public/size-{NAME}.json"
FIRST_SHA = "0b50922eb23e5796ecd441c807de6a273efd65545995cf1b1d72cfee851d4d27"


def verify(bank, first):
    if (first["sha256"] != FIRST_SHA or digest(first["by_seed"]) != FIRST_SHA
        or bank["protocol"] != NAME or bank["count"] != 192 or len(set(bank["seeds"])) != 192
        or bank["seeds"] != sorted(bank["seeds"]) or bank["seeds"][:96] != first["seeds"]
        or digest(bank["by_seed"]) != bank["sha256"] or len(bank["by_seed"]) != 192):
        raise ValueError("Invalid expanded evaluation cohort")
    for s in first["seeds"]:
        if bank["by_seed"][str(s)] != first["by_seed"][str(s)]:
            raise ValueError(f"Reviewed prefix changed at {s}")
    for s in bank["seeds"]:
        e=bank["by_seed"][str(s)]
        if (not e["text"] in bank["training"]["sentences"] or e["text"] in REPLACEMENTS
            or not all(e["expert"].get(k) is True for k in ("play_once","plan_success","check_success"))):
            raise ValueError(f"Unexpected text or native gate for seed {s}")


def ensure():
    first=read(OLD)
    if BANK.is_file():
        bank=read(BANK)
        verify(bank,first)
        return bank
    # The original receipt directory already includes some candidates beyond its first 96 successes.
    folder=EVALUATION/LABEL
    args=SimpleNamespace(output_dir=folder,source_manifest=OUT/"marked/source_manifest.json",
                         upstream=UPSTREAM,timeout=900)
    conf=protocol(args)
    if read(folder/"protocol.json")!=conf or digest(conf)!=first["protocol_sha256"]:
        raise ValueError("The source, training language or original native screen changed")
    attempts=Counter()
    while True:
        receipts=load_rows(folder,conf)
        passed,rejected,hole=contiguous_selection(receipts,count=192)
        if hole is None:break
        # Eight native workers across the two physical cards, only while the sorting queue owns both.
        slots=[5,6]*4
        todo=[s for s in range(hole,hole+min(192-len(passed),64))
              if receipts.get(s,{}).get("status") not in TERMINAL]
        if not todo or any(attempts[s]>=3 for s in todo):
            raise RuntimeError(f"Native prescreen still has an unresolved seed at {hole}")
        attempts.update(todo)
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures=[pool.submit(launch_batch,card,todo[i::len(slots)],args,conf)
                     for i,card in enumerate(slots) if todo[i::len(slots)]]
            for future in futures:future.result()
    raw=freeze_manifest(passed,rejected,conf,EVALUATION/"official192-first-draw.json")
    table=raw["by_seed"]
    changes=[]
    for row in passed:
        s=str(row["seed"])
        ent=table[s]
        valid=valid_training_language(row["episode_info"],conf)
        text=REPLACEMENTS.get(ent["text"],ent["text"])
        if text not in valid or row["valid_training_sentences"]!=valid or row["initial_arms"]!=ent["arms"]:
            raise ValueError(f"Invalid instruction or arms for {s}")
        if text!=ent["text"]:changes.append(int(s))
        ent.update(text=text,template=valid[text],training_episodes=conf["training"]["sentences"][text])
    bank=dict(raw,protocol=NAME,by_seed=table,sha256=digest(table),review={
        "first96_sha256":first["sha256"],"changed_order_phrases":changes,
        "selection":"immutable per-seed scene-valid training sentence, same rule as reviewed 96"})
    verify(bank,first)
    save(BANK,bank)
    return bank


if __name__=='__main__':
    result=ensure()
    print(result['protocol'],result['sha256'],result['seeds'][-1],flush=True)
