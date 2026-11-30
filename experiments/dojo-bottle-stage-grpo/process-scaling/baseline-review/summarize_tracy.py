"""Read completed action-period fetches using Tracy's official csvexport."""
import argparse
import bisect
import statistics
import subprocess
import json
from pathlib import Path


def events(exporter, capture, name):
    text = subprocess.check_output([exporter, "-u", "-f", name, capture]).decode("utf-8", "replace")
    rows = []
    for line in text.splitlines()[1:]:
        zone, _, _, start, duration, thread = line.rsplit(",", 5)
        if zone == name and int(duration) > 0:
            start = int(start)
            rows.append((start, start + int(duration), int(thread)))
    return sorted(rows)


def metrics(intervals):
    elapsed = [(end-start)/1e6 for start, end, _ in intervals]
    return {"count": len(elapsed), "total_ms": sum(elapsed),
            "median_ms": statistics.median(elapsed), "mean_ms": statistics.mean(elapsed)}


def match(starts, rows, intervals):
    matched = []
    for row in rows:
        start, end, thread = row
        i = bisect.bisect_right(starts, start) - 1
        if i >= 0 and end <= intervals[i][1] and thread == intervals[i][2]:
            matched.append(row)
    return matched


def summarize(exporter, capture):
    wait = events(exporter, capture, "fetchResults::waitForCompletion")
    render = events(exporter, capture, "fetchResults::updateRenderTransforms")
    ends = [r[0] for r in render]
    windows = []
    waits = []
    transforms = []
    # The next wait bounds a complete fetch. Drop the open tail of the capture.
    for w, next_wait in zip(wait, wait[1:]):
        i = bisect.bisect_left(ends, w[1])
        if i < len(render) and render[i][1] <= next_wait[0] and render[i][2] == w[2]:
            windows.append((w[0], render[i][1], w[2]))
            waits.append(w)
            transforms.append(render[i])
    windows, waits, transforms = windows[-50:], waits[-50:], transforms[-50:]
    assert len(windows) == 50 and len({w[2] for w in windows}) == 1
    trace = {"exporter": "Tracy v0.11.1 csvexport, CPU zones", "selection": "last 50 complete paired fetches, excluding open tail",
             "thread_id": windows[0][2], "start_s": windows[0][0]/1e9, "end_s": windows[-1][1]/1e9,
             "fetch_span": metrics(windows), "wait": metrics(waits), "render_transforms": metrics(transforms),
             "inside_render_transforms": {}}
    starts = [r[0] for r in transforms]
    for name in ("updateRenderTransforms::USDWrite", "UsdContext::UsdNoticeListener::handleNotice", "ParseAttribChanged",
                 "FabricHierarchy updateWorldXforms", "PhysX simulate"):
        inside = match(starts, events(exporter, capture, name), transforms)
        if inside:
            trace["inside_render_transforms"][name] = metrics(inside)
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exporter", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.exporter, args.capture)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
