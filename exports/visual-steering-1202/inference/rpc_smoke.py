"""Bounded real pi05/RoboTwin RPC call through the accepted runtime helpers.

Run from the patched RPent checkout with its environment and PYTHONPATH=.
The original runtime owns startup, warmup, CUDA arguments and process cleanup.
A JSON request supplies instruction/guidance; no external planner is needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from robots.robotwin.primitives import RoboTwinPrimitives
from robots.robotwin.robot_spec import _add_cli_args, _init_runtime
from rpent.robots.runtime import stop_owned_daemons


LOGGER = logging.getLogger(__name__)


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


class Events:
    def emit(self, event) -> None:
        LOGGER.info("runtime: %s", event)


def capture(primitive: RoboTwinPrimitives, output: Path, name: str) -> dict:
    from PIL import Image

    observation = primitive._build_lingbot_observation()
    arrays = {
        camera: np.asarray(view["rgb"])
        for camera, view in observation["views"].items()
    }
    arrays["qpos_target14"] = np.asarray(
        observation["robot_state"]["qpos_target14"]
    )
    np.savez(output / f"{name}.npz", **arrays)
    Image.fromarray(arrays["head"]).save(output / f"{name}-head.png")
    metadata = {
        "task_language": observation["task_language"],
        "head_shape": list(arrays["head"].shape),
        "episode_status": primitive.status(),
    }
    write_json(output / f"{name}.json", metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _add_cli_args(parser, use_dashboard=False)
    # Old accepted RPent uses vla_backend; current RPent uses am_backend.
    backend_field = "am_backend" if any(
        action.dest == "am_backend" for action in parser._actions
    ) else "vla_backend"
    parser.set_defaults(**{backend_field: "pi05"})
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunks", type=int, required=True)
    requests = parser.add_mutually_exclusive_group(required=True)
    requests.add_argument("--request-json", type=Path)
    requests.add_argument("--stdin", action="store_true")
    parser.add_argument(
        "--request-wait-seconds", type=float, default=0,
        help="Wait 0–180 seconds for --request-json after saving the initial image.",
    )
    args = parser.parse_args()
    if getattr(args, backend_field) != "pi05" or args.chunks < 1:
        parser.error("this smoke requires pi05 and --chunks >= 1")
    if not 0 <= args.request_wait_seconds <= 180:
        parser.error("--request-wait-seconds must be between 0 and 180")
    if args.request_wait_seconds and not args.request_json:
        parser.error("--request-wait-seconds requires --request-json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Set before original spawn_server; its owned child inherits this path.
    os.environ["RPENT_PI05_INPUT_RECORD_DIR"] = str(output / "policy_inputs")
    events = Events()
    owned = []
    try:
        owned, runtime = _init_runtime(args, output, events, components=None)
        primitive = RoboTwinPrimitives(check_cancelled=lambda: None, **runtime)
        initial = capture(primitive, output, "initial")
        LOGGER.info("ready for request; original head: %s", output / "initial-head.png")
        LOGGER.info("native instruction: %s", initial["task_language"])
        if args.stdin:
            request = json.loads(sys.stdin.readline())
        else:
            if args.request_wait_seconds:
                LOGGER.info("waiting for request file: %s", args.request_json)
                deadline = time.monotonic() + args.request_wait_seconds
                while not args.request_json.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"request file did not arrive: {args.request_json}")
                    time.sleep(0.25)
            request = json.loads(args.request_json.read_text(encoding="utf-8"))
        if not isinstance(request, dict) or set(request) - {"instruction", "guidance", "prompt"}:
            raise ValueError("request must contain only instruction/guidance/prompt")
        write_json(output / "request.json", request)
        result = primitive.pi05_act(chunks=args.chunks, **request)
        write_json(output / "tool-result.json", result.data)
        final = capture(primitive, output, "final")
        finished = primitive.finish(
            status="completed", summary="Bounded frozen-policy guidance RPC smoke completed."
        )
        write_json(output / "finish.json", finished.data)
        receipt = {
            "task_name": args.task_name,
            "task_config": args.task_config,
            "seed": args.seed,
            "requested_chunks": args.chunks,
            "executed_steps": result.data.get("executed_steps", 0),
            "native_success": final["episode_status"].get("eval_success") is True,
            "finish_recorded": finished.data.get("_finish") is True,
            "policy_input_records": len(list((output / "policy_inputs").glob("*.json"))),
        }
        write_json(output / "receipt.json", receipt)
        LOGGER.info("RPC smoke receipt: %s", json.dumps(receipt))
        return 0 if receipt["executed_steps"] > 0 and receipt["finish_recorded"] else 1
    except Exception as error:
        write_json(output / "error.json", {"error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        stop_owned_daemons(
            {f"smoke_{index}": daemon for index, daemon in enumerate(owned)}, events
        )


if __name__ == "__main__":
    raise SystemExit(main())
