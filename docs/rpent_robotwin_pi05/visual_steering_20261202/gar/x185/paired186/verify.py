"""Offline consistency checks of the two Astra × GAR drawer cases. No network, model or GPU."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "drawer-1997-1097.zip"
DIGEST = "f345bcd686931c216838c348da910e3ad0f61a59a1b0b07914f16ff2b9e4fdd0"


def digest(b):
    return sha256(b).hexdigest()


def verify(z):
    seen = set()
    count = Counter()
    expected = {
        "1997": {"direct", "100000-auto", "100000-pair", "100000-check", "180000-auto"},
        "1097": {"direct", "100000-auto", "100000-pair", "100000-check", "100000-confirm",
                 "180000-auto", "180000-check"},
    }

    def get(path):
        seen.add(path)
        return z.read(path)

    def doc(path):
        return json.loads(get(path))

    def load(path):
        with np.load(BytesIO(get(path)), allow_pickle=False) as a:
            data = {k: a[k] for k in a.files}
        assert all(np.isfinite(x).all() for x in data.values())
        return data

    def image(path):
        raw = get(path)
        if path.startswith("png/"):
            assert path == "png/" + digest(raw) + ".png"
        with Image.open(BytesIO(raw)) as im:
            assert im.format == "PNG"
            return np.asarray(im.convert("RGB"))

    def draft(t):
        raw = get(t["draft"])
        assert t["draft"] == "draft/" + digest(raw) + ".npz"
        d = load(t["draft"])
        assert d["proposal"].shape == (160, 14)
        assert digest(d["proposal"].tobytes()) == t["action_hash"]
        return d

    def match(x, y):
        assert np.array_equal(x, y)

    def direct(run):
        log = doc(run["state_log"])
        history = log["boundaries"]
        assert len(history) == len(log["cameras"])
        assert len(log["terminal_rgb"]) == 3
        for p in log["terminal_rgb"]:
            assert image(p).shape == (240, 320, 3)
        count["direct_states"] += len(history)
        entry = 0
        for t in run["turns"]:
            start, end = t["start"], t["end"]
            b = history[entry]
            assert start == b["steps"] == t["input"]["steps"]
            for field, value in t["input"]["poses"].items():
                np.testing.assert_allclose(value, b["state"][field], atol=5.01e-7, rtol=0)
            assert t["input"]["prompt"] and doc(t["schema"])["type"] == "object"
            assert len(t["images"]) == 3
            assert [digest(image(p).tobytes()) for p in t["images"]] == t["wire_pixel_sha256"]
            tool = t["sent"]["tool"]
            assert t["output"]["call"] == {tool: t["sent"]["args"]}
            assert tool == t["receipt"]["tool"]
            if tool != "sample_world_xyz":
                entry += 1
                assert history[entry]["command"]["action"] == tool
            assert history[entry]["steps"] == end
            count["direct_calls"] += 1
        assert entry + 1 == len(history)
        assert history[-1]["steps"] == run["steps"] and history[-1]["status"]["eval_success"] == run["success"]
        assert round(sum(t["stats"]["seconds"] for t in run["turns"]), 3) == run["model_s"]
        assert round(run["total_s"] - run["init_s"], 3) == run["wall_s"]

    index = doc("index.json")
    rows = index["runs"]
    assert len(rows) == 12
    assert {r["path"] for r in rows} == {f"{s}/{k}/run.json" for s in expected for k in expected[s]}
    for row in rows:
        path = row["path"]
        run = doc(path)
        assert all(run[k] == v for k, v in row.items() if k != "path")
        mode = run["mode"]
        n = run["steps"]
        turns = run.get("turns", [])
        assert len(turns) == run["calls"]
        if mode == "direct":
            direct(run)
            continue
        weight = run["checkpoint_step"]
        seed = run["seed"]
        base = doc(f"{seed}/{weight}-auto/run.json")
        assert base["checkpoint"] == run["checkpoint"] and base["task"] == run["task"]
        a = load(run["trajectory"])
        assert a["commands"].shape == (n, 14)
        assert a["states"].shape == (n + 1, 40) and a["world"].shape == (n + 1, 2, 3)
        count["gar_executed"] += n
        if mode == "auto":
            match(a["raw"].reshape(-1, 14)[:n], a["commands"])
            assert len(a["images"]) == len(run["rgb_steps"])
            if weight == 100000:
                assert {k: digest(t.tobytes()) for k, t in a.items()} == run["source_hashes"]
            else:
                for k, event in enumerate(run["gar_calls"]):
                    assert digest(a["raw"][k].tobytes()) == event["action_hash"]
                assert run["rgb_missing_steps"] == ([320, 480, 640] if seed == 1097 else [])
            continue
        ref = load(base["trajectory"])
        for k in ("states", "world", "commands"):
            stop = 160 if k == "commands" else 161
            match(a[k][:stop], ref[k][:stop])
        step = 0
        for i, t in enumerate(turns):
            assert t["number"] == i + 1 and t["start"] == step
            assert t["request"]["seed"] == seed and t["request"]["call"] == t["call"]
            pred = draft(t)
            match(a["states"][step], pred["state"])
            assert len(t["images"]) == 4 and t["input"] and doc(t["schema"])["type"] == "object"
            rgb = np.stack([image(p) for p in t["images"][:3]])
            assert image(t["images"][3]).shape == (480, 640, 3)
            if step in (0, 160):
                match(rgb, ref["images"][step // 160])
                if t["version"] == 1:
                    match(pred["proposal"], ref["raw"][step // 160])
            raw = t["output"]
            submitted = t["submitted"]
            assert all(submitted[k] == v for k, v in raw.items() if k != "edits")
            edits = []
            for e in raw["edits"]:
                assert e["target"] in ("opening", "xyz")
                value = e["opening"] if e["target"] == "opening" else [e[k] for k in "xyz"]
                edits.append({"slot": e["slot"], "arm": e["arm"], e["target"]: value})
            assert submitted["edits"] == edits
            decision = submitted["decision"]
            if decision == "accept":
                assert not submitted["edits"]
                end = min(step + 160, n)
                match(pred["proposal"][:end - step], a["commands"][step:end])
                step = end
            else:
                assert decision == "edit" and submitted["edits"]
            assert step == t["end"]
            count[decision] += 1
        assert step == n
        assert round(sum(t["submitted"]["seconds"] for t in turns), 3) == run["model_s"]
        if run["status"] == "no_accept":
            assert n == 640 and seed == 1097 and run["success"] is None
            assert len([t for t in turns if t["start"] == 640]) == 9
            for k in ("states", "world"):
                match(a[k][:481], ref[k][:481])
        if weight == 180000:
            assert [t["submitted"]["edits"][0]["slot"] for t in turns[1:4]] == [93, 87, 93]
            assert turns[2]["action_hash"] == turns[4]["action_hash"]
            assert turns[2]["images"] == turns[4]["images"]
    for t in index["second_segment_replays"]:
        case = doc(f"{t['seed']}/{t['checkpoint_step']}-check/run.json")
        trial = load(t["trace"])
        turn = case["turns"][t["review_number"] - 1]
        assert turn["start"] == 160 and turn["request"]["gar"]["goals"] == t["target"]
        match(trial["executed"], draft(turn)["proposal"][:t["executed"]])
        record = load(case["trajectory"])
        match(trial["prefix"], record["commands"][:160])
        for k in ("world", "states"):
            match(trial[k][:161], record[k][:161])
            assert len(trial[k]) == t["end"] + 1
        count["replays"] += 1
        count["stable_replays"] += t["stable"]
    assert count == dict(accept=20, edit=23, direct_calls=34, direct_states=31, gar_executed=5167,
                         replays=12, stable_replays=8), count
    assert len(seen) == len(z.namelist()) and seen == set(z.namelist())
    print("12 runs, all archive entries checked", dict(count))


def physics(z):
    """Optional CPU-only replication of the interrupted 640 commands under recovery185."""
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("VK_DRIVER_FILES") == "/dev/null"
    import agent_physics as ap
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    ap.np = np
    prepare_physics()
    sim.init()
    row = sim.bank(0)["by_seed"]["1097"]
    ep = sim.make(0, 1097, row["episode_info"])
    try:
        ep.env.set_task_language(row["text"])
        with np.load(BytesIO(z.read("1097/100000-pair/trajectory.npz")), allow_pickle=False) as tr:
            logs = [ap.trace(sim, ep)]
            for command in tr["commands"]:
                ep.task.take_action(command.copy(), action_type="qpos")
                logs.append(ap.trace(sim, ep))
            assert len(logs) == 641 and not ep.task.eval_success
            for k, arr in zip(("states", "world"), zip(*logs)):
                np.testing.assert_array_equal(tr[k], np.asarray(arr))
        print("CPU replay verified through step 640")
    finally:
        sim.close(ep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--physics", action="store_true")
    opt = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert digest(ARCHIVE.read_bytes()) == DIGEST
    with ZipFile(ARCHIVE) as z:
        verify(z)
        if opt.physics:
            physics(z)
