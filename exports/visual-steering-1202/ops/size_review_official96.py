"""Review the fixed size-ranking assignments against native receipts and original training text."""
import argparse
from pathlib import Path

from size_official_cohort import (EVALUATION, LABEL, OUT, UPSTREAM, contiguous_selection, digest, load_rows,
                                  protocol, read, save, valid_training_language)

REVIEW = "official96-training-seen-v2"
ORIGINAL_SHA = "fe7248adbae11fc61a4e6e4f11414f4f4028d123ecd884a9c3448c834771a1bc"
REPLACEMENTS = {
    "Grab large block, place it, then medium block and small block, arranging by size centrally.":
        "Grab large block, medium block, and small block, set them centrally, ordered by size.",
    "Pick large block, medium block, and small block sequentially and move them to the center.":
        "Bring large block, medium block, and small block to the center, sorting largest to smallest.",
    "Set large block first, medium block second, and small block third, ordered at the center.":
        "Set large block, medium block, and small block in the center area, arranging from largest to smallest.",
}


def reviewed(args):
    original = read(args.original)
    conf = protocol(args)
    if original["sha256"] != ORIGINAL_SHA or digest(original["by_seed"]) != ORIGINAL_SHA:
        raise ValueError("Unexpected original seed-to-instruction table")
    if original["protocol_sha256"] != digest(conf) or original["training"] != conf["training"]:
        raise ValueError("Training metadata or native instruction generator has changed")
    selected, rejected, hole = contiguous_selection(load_rows(args.receipts, conf))
    if hole is not None or [r["seed"] for r in selected] != original["seeds"] or rejected != original["rejected"]:
        raise ValueError("Native seed gate and recorded sequence disagree")

    training = conf["training"]["sentences"]
    table, changes, scene_language = {}, [], {}
    for native in selected:
        seed = native["seed"]
        entry = original["by_seed"][str(seed)]
        params = native["episode_info"]
        key = tuple(sorted(params.items()))
        if key not in scene_language:
            scene_language[key] = valid_training_language(params, conf)
        legal = scene_language[key]
        text = entry["text"]
        arms = [params[k] for k in ("{a}", "{b}", "{c}")]
        references = {"initial_xyz":native["initial_xyz"], "initial_quat":native["initial_quat"],
                      "receipt_sha256":digest(native), "episode_info":params, "arms":arms,
                      "training_episodes":training[text], "template":legal[text], "legal_training_count":len(legal)}
        if (any(entry[k] != value for k,value in references.items()) or arms != native["initial_arms"]
                or legal != native["valid_training_sentences"] or original["runtime_sources"] != native["runtime_sources"]
                or any(entry["expert"][k] is not True or native[k] is not True
                       for k in ("play_once","plan_success","check_success"))):
            raise ValueError(f"Seed {seed} disagrees with its expert receipt or official language bindings")
        new_text = REPLACEMENTS.get(text, text)
        if new_text not in legal:
            raise ValueError(f"Reviewed text is not official and scene-valid at seed {seed}")
        table[str(seed)] = dict(entry, text=new_text, template=legal[new_text], training_episodes=training[new_text])
        if new_text != text:
            changes.append(dict(seed=seed, before=text, after=new_text))
    if len(table)!=96 or len(changes)!=7 or len(rejected)!=9:
        raise ValueError("Unexpected reviewed cohort size")
    return dict(original, protocol=REVIEW, by_seed=table, sha256=digest(table), review=dict(
        previous_protocol=LABEL, previous_table_sha256=ORIGINAL_SHA, changes=changes,
        exact_training_sentences_used=len({e["text"] for e in table.values()}), selection="fixed reviewed assignment"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=EVALUATION/f"instructions-{LABEL}.json")
    parser.add_argument("--receipts", type=Path, default=EVALUATION/LABEL)
    parser.add_argument("--source-manifest", type=Path, default=OUT/"marked/source_manifest.json")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = reviewed(args)
    if args.output.exists() and read(args.output) != data:
        raise ValueError(f"Existing reviewed table differs: {args.output}")
    save(args.output, data)
    print(data["sha256"], len(data["by_seed"]), data["review"]["exact_training_sentences_used"],
          [row["seed"] for row in data["review"]["changes"]])


if __name__ == "__main__":
    main()
