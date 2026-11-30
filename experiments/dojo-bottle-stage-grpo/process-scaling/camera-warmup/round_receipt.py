"""Compare whole production rounds, excluding the diagnostic slot and training process startup."""
from pathlib import Path
from summarize import cycle, read, save

def receipt(root):
    base = read(root / "before.json")
    latest = read(root / "timing.json")
    change = read(root / "apply.json")["applied"]
    previous, current = base["checkpoint"][-2:]
    original = cycle(base, previous["time"], current["time"])
    original["epoch"] = current["step"]
    bounds = [c for c in latest["checkpoint"] if c["step"] > change["completed"]]
    for checkpoint in bounds:
        # The simulator logs include both GPU branches. Its slowest branch sets wall time.
        prior = next((x["time"] for x in latest["checkpoint"] if x["step"] == checkpoint["step"]-1), change["time"])
        fast = cycle(latest, max(prior, change["time"]), checkpoint["time"])
        if fast and checkpoint["step"] % 10 and fast["first_sim"] > change["time"]:
            fast["epoch"] = checkpoint["step"]
            break
    else:
        return None
    workers = [read(root / name) for name in ("active-workers.json","second-wave-workers.json")]
    assert all(card["mode"]=="train" and all(w and "stride=20" in w for w in card["workers"]) and len(card["workers"])==4
               for wave in workers for card in wave.values())
    comparison = read(root / "public/comparison.json")
    before, after = [list(comparison["variants"][k]["resets"].values()) for k in ("repeat","fast10")]
    recent = [w for group in read(root/"before-diagnose.json")["recent_work"].values() for w in group]
    raw = [r for r in base["rounds"] if r["epoch"] in (59,61)]
    estimate = 2 * (max(before)-max(after))
    result = dict(baseline=original, fast=fast,
                  scope="From the first simulator launch to the complete checkpoint; no independent evaluation in these two rounds.",
                  shift_s=original["wall_from_first_sim_s"]-fast["wall_from_first_sim_s"],
                  reset_ab_two_waves_s=estimate, reset_actual_shift_s=original["reset_s"]-fast["reset_s"],
                  ordinary_rounds_before=raw, workers_per_wave=workers,
                  before_horizon=dict(card_waves=len(recent),waves_hitting_limit=sum(w["max_steps"]==700 for w in recent),
                                      episode_count=sum(w["n"] for w in recent),at_limit=sum(w["at_limit"] for w in recent)),
                  applied_config={"training_warmup_captures":change["training_captures"],"independent_eval_warmup_captures":change["eval_captures"]})
    save(root / "public/rounds.json",result)
    return result

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    result=receipt(root)
    if result: print(result["baseline"]["epoch"],result["fast"]["epoch"],round(result["shift_s"],1),round(result["reset_actual_shift_s"],1))
    else: print("Waiting for a complete training round using 10 warmup captures.")
