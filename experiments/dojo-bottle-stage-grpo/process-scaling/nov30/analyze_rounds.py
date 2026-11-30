"""Cost on the wall clock. Parallel cards and processes are counted only once."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

here = Path(__file__).resolve().parent
run = json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else here/"timing-input.json").read_bytes())
scalars = run["scalars"]
cards = run["gpus"]
rounds = []
slot_steps = useful_steps = full_shards = shards = 0
card_finish_gap = []
reset_attempts = []
success_actions = []
for epoch in range(31, 39):
    ix = str(epoch - 1)
    wall, end = scalars["time/step"][ix]
    assert ix not in scalars["time/env/evaluate"]
    waves = [[s for s in card["waves"] if s["mode"] == "train" and end-wall-2 <= s["time"] <= end+2]
             for card in cards.values()]
    assert all(len(rows) == 2 for rows in waves)
    reset_attempts.extend(r for card in cards.values() for part in card["parts"] for r in part
                          if r["event"]=="reset_attempt" and end-wall <= r["time"] <= end)
    parts = Counter()
    for pair in zip(*waves):
        current = max(pair, key=lambda wave: wave["time"])
        card_finish_gap.append(abs(pair[0]["time"] - pair[1]["time"]))
        op = current["timed_operations"]
        parts.update({
            "physics_step": op["physics_step"],
            "reset": current["reset_wall_s"],
            "boot": current["seconds_with_startup"] - current["rollout_seconds"] - current["reset_wall_s"],
            "physics_write_update": op["physics"] - op["physics_step"],
            "control": current["action_seconds"] - op["physics"] - op["reward"],
            "judging": op["reward"],
            "render": op["render"],
        })
        for (gpu, card), wave in zip(cards.items(), pair):
            rows = [row for row in card["lanes"] if row["mode"] == "train" and abs(row["time"] - wave["time"]) < 1]
            assert len(rows) == 1 and wave["lanes_per_process"] == [8]*4
            row = rows[0]
            success_actions.extend(length for length,won in zip(row["actions"], row["successes"]) if won)
            for i in range(0, 32, 8):
                actions = row["actions"][i:i+8]
                assert len(set(row["layouts"][i:i+8])) == 1
                useful_steps += sum(actions)
                slot_steps += 8 * max(actions)
                full_shards += max(actions) == 700
                shards += 1
    parts["policy"] = scalars["time/rollout/predict"][ix][0]
    parts["update"] = scalars["time/actor_training"][ix][0]
    parts["remaining"] = wall - sum(parts.values())
    assert parts["remaining"] >= 0
    rounds.append(dict(epoch=epoch, seconds=wall, sampling=scalars["time/generate_rollouts"][ix][0], parts=dict(parts)))

summary = {k: round(mean(r["parts"][k] for r in rounds), 2) for k in rounds[0]["parts"]}
result = dict(rounds=rounds, mean_s=round(mean(r["seconds"] for r in rounds),2), mean_part_s=summary,
              range_s=[round(f(r["seconds"] for r in rounds),1) for f in (min,max)],
              mean_sample_s=round(mean(r["sampling"] for r in rounds),2),
              scheduled_robot_actions=useful_steps, occupied_or_waiting_slots=slot_steps,
              end_wait_fraction=round(1-useful_steps/slot_steps,5), full_length_shards=full_shards,
              total_shards=shards, median_card_end_difference_s=round(median(card_finish_gap),2),
              reset_attempts=len(reset_attempts), reset_attempts_with_invalid_slots=sum(bool(r["invalid"]) for r in reset_attempts),
              median_individual_reset_s=round(median(r["seconds"] for r in reset_attempts),2),
              training_successes=len(success_actions), successes_after_500=sum(n>500 for n in success_actions),
              successes_after_600=sum(n>600 for n in success_actions), last_success_step=max(success_actions),
              independent_evaluations={0 if i=="0" else int(i)+1:dict(success=round(32*v[0]), episodes=32,
                     seconds=round(scalars["time/env/evaluate"][i][0],1) if i in scalars["time/env/evaluate"] else None) for i,v in scalars["eval/success_once"].items()})
(here/"analysis.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="rounds"},indent=2))
