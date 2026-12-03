"""Summarize a completed four-update benchmark; exclude update 1 from timing."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics


def summarize(receipt: Path):
    outcome = json.loads((receipt / "outcome.json").read_text())
    assert outcome["exit_code"] == 0 and outcome["cleanup_completed"]
    rows = {}
    for rank in range(2):
        values = [json.loads(line) for line in (receipt / "benchmark" / f"rank{rank}.jsonl").read_text().splitlines()]
        assert [row["step"] for row in values] == [1, 2, 3, 4]
        assert all(row["rank"] == rank for row in values)
        assert all(math.isfinite(row[key]) for row in values for key in ("seconds", "loss", "grad_norm"))
        rows[rank] = values
    micros = {row["micro_batch_size"] for values in rows.values() for row in values}
    assert len(micros) == 1
    micro = micros.pop()
    batches = {row["global_batch_size"] for values in rows.values() for row in values}
    assert len(batches) == 1
    batch = batches.pop()
    assert batch % (2 * micro) == 0
    assert all(row["gradient_accumulation"] == batch // 2 // micro for values in rows.values() for row in values)
    # Wall time of a distributed update follows the slower rank.
    seconds = [max(rows[rank][i]["seconds"] for rank in range(2)) for i in (1, 2, 3)]
    result = {
        "micro_batch_size": micro, "global_batch_size": batch,
        "gradient_accumulation": batch // 2 // micro,
        "timed_steps": [2, 3, 4], "step_seconds_max_rank": seconds,
        "mean_seconds": statistics.mean(seconds), "median_seconds": statistics.median(seconds),
        "samples_per_second": batch / statistics.mean(seconds),
        "cleanup_completed": True,
        "ranks": {
            str(rank): {
                "peak_allocated_bytes_all_steps": max(row["max_memory_allocated_bytes"] for row in values),
                "peak_reserved_bytes_all_steps": max(row["max_memory_reserved_bytes"] for row in values),
                "device_total_memory_bytes": values[0]["device_total_memory_bytes"],
                "mean_seconds_steps_2_to_4": statistics.mean(row["seconds"] for row in values[1:]),
            } for rank, values in rows.items()
        },
    }
    (receipt / "benchmark-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    print(json.dumps(summarize(parser.parse_args().receipt), indent=2))
