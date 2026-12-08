"""Compare the full 500-update cycle, including a preceding background writer."""
import json
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS


def refresh_decision(decision, output, save_every):
    report = json.loads(decision.read_bytes())
    if "estimated_cycle_s" in report:
        return report
    target = int(report["checkpoint"])
    samples = []
    for run in sorted(output.glob("launches/*/driver-identity.json"), reverse=True):
        pid = json.loads(run.read_bytes())["pid"]
        for path in (output.parent / "tensorboard").glob(f"events.out.tfevents.*.{pid}.*"):
            acc = EventAccumulator(str(path), size_guidance={SCALARS: 0}).Reload()
            if "time/step" in acc.Tags()["scalars"]:
                samples.extend(e.value for e in acc.Scalars("time/step")
                               if target - 1000 <= e.step + 1 <= target
                               and (e.step + 1) % save_every not in (0, 1, 2))
        if samples:
            break
    if not samples:
        report["applied"] = False
        return report
    compute = median(samples) * save_every
    capture = max(row["return_seconds"] for row in report["ranks"])
    writing = report["receipt"].get("background_write_seconds", 0)
    native = compute + report["native_seconds"]
    staged = capture + max(compute, writing)
    report.update(regular_step_median_s=median(samples), measured_steps=len(samples), save_every=save_every,
                  estimated_cycle_s={"native": native, "host_staging": staged},
                  applied=bool(report["matched"] and report["receipt"].get("storage") == "host_ram_then_data2"
                               and staged < native))
    tmp = decision.with_suffix(".timing-pending")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(decision)
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(refresh_decision(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])),
                     indent=2))
