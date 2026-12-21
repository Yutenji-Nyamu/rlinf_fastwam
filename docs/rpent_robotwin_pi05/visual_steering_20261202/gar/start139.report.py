"""Recompute the paired reset comparison from the published, path-free record."""
import json
from pathlib import Path
import statistics as st
import sys


def rounded(value):
    return round(value, 6)


def aggregate(phase):
    samples = phase["samples"]
    assert len(samples) == 8
    obs = [s["observations"][0] for s in samples]
    shots = [k for k in obs[0] if k.endswith(".take_picture")]
    assert len(shots) == 4 and shots[0] == "left.take_picture"
    assert all([k for k in v if k.endswith(".take_picture")] == shots for v in obs)
    assert all(sum(k.endswith(".take_picture") for k in s["observations"][1]) == 3 for s in samples)
    assert all(len(s["observations"]) == 2 for s in samples)
    # Timers are nested. Use direct children only when computing residuals.
    rows = []
    for s, v in zip(samples, obs):
        rows.append(dict(
            setup=s["setup"],
            setup_excluding_first_obs=s["setup"]-v["total"],
            first_obs=v["total"],
            transfer=v.get("transfer", 0.),
            update_render=v["update_render"],
            capture=v["update_picture"],
            first_take=v[shots[0]],
            later_takes=sum(v[k] for k in shots[1:]),
            fetch=sum(t for k,t in v.items() if k.endswith((".get_picture",".get_picture_cuda"))),
            rgb=v["get_rgb"],
            depth=v.get("get_depth", 0.),
            other=v["total"]-sum(v.get(k,0.) for k in
                                 ("transfer","update_render","update_picture","get_rgb","get_depth")),
            policy_observe=s["policy_observe"]))
    medians = {k: rounded(st.median(r[k] for r in rows)) for k in rows[0]}
    fractions = {k: rounded(sum(r[k] for r in rows)/sum(r["first_obs"] for r in rows))
                 for k in ("update_render","capture","first_take","later_takes","fetch","rgb","other")}
    fractions["obs_over_setup"] = rounded(sum(r["first_obs"] for r in rows)/sum(r["setup"] for r in rows))
    details = {k: rounded(st.median(v[k] for v in obs)) for k in shots}
    construction = {k: rounded(st.median(s["construction"][k] for s in samples))
                    for k in samples[0]["construction"]}
    return dict(wall_s=rounded(phase["wall_s"]), median_s=medians,
                first_obs_ratios=fractions, median_shots_s=details, construction_median_s=construction)


def analyze(record):
    warm, native, reuse = record["phases"]
    assert [x["phase"] for x in record["phases"]] == ["warm","native","reuse"]
    phases = {x["phase"]: aggregate(x) for x in record["phases"]}
    pairs = list(zip(native["samples"],reuse["samples"]))
    assert all(a["seed"] == b["seed"] for a,b in pairs)
    assert all(a["state"] != b["state"] for a,b in zip(warm["samples"],native["samples"]))
    def columns(values):
        return list(map(rounded,map(st.mean,zip(*values))))
    metrics = dict(
        wall_saved_s=rounded(native["wall_s"]-reuse["wall_s"]),
        wall_saved_fraction=rounded(1-reuse["wall_s"]/native["wall_s"]),
        state_matches=sum(a["state"] == b["state"] for a,b in pairs),
        rgb_scene_matches=sum(a["rgb"] == b["rgb"] for a,b in pairs),
        rgb_camera_matches=[sum(a["rgb"][j] == b["rgb"][j] for a,b in pairs) for j in range(3)],
        mean_mae=columns(b["mae"] for a,b in pairs),
        mean_fraction_changed=columns(b["fraction"] for a,b in pairs),
        max_change=list(map(max,zip(*(b["peak"] for a,b in pairs)))))
    # Each changed uint8 channel contributes at least 1 to L1. A change of
    # 2 or more contributes at least one extra unit. Recover integer sums
    # from the per-frame means, whose rounding is below 0.01 counts.
    size = 320*240*3
    changed = sum(round(frac*size) for _,b in pairs for frac in b["fraction"])
    absolute = sum(round(mae*size) for _,b in pairs for mae in b["mae"])
    metrics["channels"] = dict(total=size*len(pairs)*3, changed=changed, l1=absolute,
                               one_level_at_least=max(0,2*changed-absolute))
    if len(record["drain"]) == 8:
        metrics["mean_native_repeat_mae"] = columns(row["native_repeat_mae"] for row in record["drain"])
        metrics["offload_median_s"] = {name: rounded(st.median(row[name] for row in record["drain"]))
                                      for name in ("reuse","native","warm")}
    return dict(phases=phases, comparison=metrics)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("start139.json")
    report = json.loads(path.read_bytes())
    summary = analyze(report)
    if "summary" in report:
        assert report["summary"] == summary
    print(json.dumps(summary, indent=2))
