"""CPU checks: exact training-language intersection, ordered screening, freeze."""
from itertools import product
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from size_official_cohort import (
    OUT, UPSTREAM, contiguous_selection, digest, freeze_manifest, protocol,
    read, valid_training_language,
)


def main():
    conf = protocol(SimpleNamespace(upstream=UPSTREAM, source_manifest=OUT / "marked/source_manifest.json"))
    training = conf["training"]["sentences"]
    assert len(training) == 33 and sum(map(len, training.values())) == 50
    legal_by_arms = {}
    for arms in product(("left", "right"), repeat=3):
        params = dict(zip(("{A}", "{B}", "{C}", "{a}", "{b}", "{c}"),
                          ("large block", "medium block", "small block", *arms)))
        legal = valid_training_language(params, conf)
        assert legal and set(legal) <= set(training)
        for text in legal:
            mentioned = re.findall(r"the (left|right) arm", text)
            assert not mentioned or mentioned == list(arms), (arms, text)
        legal_by_arms[arms] = (params, legal)
    print("PASS: 50 training episodes/33 exact sentences; all 8 arm combinations intersect legally")

    params, legal = legal_by_arms[("left", "right", "left")]
    def passed(seed):
        return dict(seed=seed, status="passed", play_once=True, plan_success=True, check_success=True,
                    initial_xyz=[[-.1, 0, .77], [.1, 0, .765], [-.2, 0, .76]],
                    initial_quat=[[1, 0, 0, 0]] * 3, initial_arms=["left", "right", "left"],
                    episode_info=params, valid_training_sentences=legal, runtime_sources={"task": "fixture"})
    rows = {100000: passed(100000), 100001: dict(seed=100001, status="infrastructure_error"),
            100002: passed(100002), 100003: passed(100003)}
    selected, rejected, hole = contiguous_selection(rows, count=2)
    assert [row["seed"] for row in selected] == [100000] and hole == 100001 and rejected == []
    rows[100001] = dict(seed=100001, status="expert_failed", plan_success=False, check_success=False)
    selected, rejected, hole = contiguous_selection(rows, count=2)
    assert [row["seed"] for row in selected] == [100000, 100002] and hole is None
    assert [row["seed"] for row in rejected] == [100001]
    print("PASS: infrastructure hole blocks selection; real expert failure advances ordered cohort")

    with TemporaryDirectory() as folder:
        path = Path(folder) / "frozen.json"
        first = freeze_manifest(selected, rejected, conf, path)
        second = freeze_manifest(selected, rejected, conf, path)
        assert first == second == read(path) and first["sha256"] == digest(first["by_seed"])
        assert all(row["text"] in legal for row in first["by_seed"].values())
        changed = [selected[0], passed(100003)]
        try:
            freeze_manifest(changed, rejected, conf, path)
        except ValueError:
            pass
        else:
            raise AssertionError("A changed cohort overwrote the frozen paired protocol")
        assert read(path) == first
    print("PASS: deterministic text and idempotent freeze; changed cohort cannot overwrite")


if __name__ == "__main__":
    main()
