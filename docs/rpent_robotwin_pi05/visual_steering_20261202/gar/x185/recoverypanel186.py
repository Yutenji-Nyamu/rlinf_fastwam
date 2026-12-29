"""Join released 48-scene receipts to distinguish controller changes from intervention."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def index(records):
    by_case = {(int(r["t"]), int(r["seed"])): r for r in records}
    assert len(by_case) == len(records) == 240
    return by_case


def main():
    manifest = read("native48.json")
    orig = index(read("failuremap186.json")["rows"])
    replay = index(read("measure186.json")["servo"])
    with (ROOT / "semextra186_index.csv").open(encoding="utf-8-sig", newline="") as f:
        teacher = index(list(csv.DictReader(f)))
    rows = []
    for t, task in enumerate(manifest["tasks"]):
        for s, episode, layout, mark, added, _ in task["cases"]:
            key = t, s
            a, b, c = orig[key], replay[key], teacher[key]
            assert (a["x"], a["stable"]) == (b["orig"], b["orig_stable"])
            assert int(c["sentence_from_episode"]) == episode and task["task"] == c["task"]
            assert not c["layout_sha256"] or c["layout_sha256"] == layout
            out = int(mark == "new" and not added)
            rows.append(dict(t=t, task=task["task"], seed=s, outside185=out,
                             native_x=int(a["x"]), native_stable=int(a["stable"]),
                             replay_x=int(b["ok"]), replay_stable=int(b["stable"]),
                             changed=int(a["x"] != b["ok"]), native_pi=int(a["native"]),
                             pi_gar_180=int(a["react180"]), stage=a["stage"],
                             flags="|".join(f"{k}@{v}" for k, v in a["flags"].items()
                                            if k != "reject_early_test"),
                             teacher=c["recipe"], goals=c["goals"],
                             state_feedback=c["state_feedback"]))
    assert index(rows).keys() == orig.keys() == teacher.keys() == replay.keys()
    assert sum(r["outside185"] for r in rows) == 162
    for t in [0, 1, 2, 3, 4, None]:
        cases = [r for r in rows if t is None or r["t"] == t]
        u = [r for r in cases if r["outside185"]]
        fail = [r for r in cases if not r["native_x"]]
        unchanged = [r for r in fail if not r["replay_x"]]
        print(t, len(u), sum(r["native_x"] for r in u), sum(r["native_pi"] for r in u),
              len(fail), len(unchanged), sum(r["pi_gar_180"] for r in unchanged),
              sum(r["outside185"] for r in unchanged), sum(r["changed"] for r in cases))
    with (ROOT / "recoverypanel186.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
