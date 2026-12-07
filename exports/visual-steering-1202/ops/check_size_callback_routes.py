"""Exercise all correction routing branches on a recorded camera frame without a paid call."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from size_runtime import B, OUT
sys.path.insert(0, str(B / "inference"))
import size_eval_episode as bench


def main():
    scene = OUT / "dev-monitor-fresh/seed-370007"
    turn = next(x for x in json.loads((scene / "interventions.json").read_bytes()) if x.get("delivered"))
    step = turn["step"]
    with np.load(scene / f"observer-{step:04}.npz") as packet:
        head, depth = packet["rgb"], packet["depth"]
    src = turn["direct"]["grasp_uv"]
    candidate = [src[0] + 1, src[1]]
    observation = {"views": {"head": {"rgb": head}}, "robot_state": {
        f"{arm}_{key}": value for arm in bench.ARMS for key, value in
        (("gripper", 1), ("tcp_pose", [0, 0, 0]))}}
    with TemporaryDirectory() as tmp:
        episode = object.__new__(bench.Episode)
        episode.step, episode.out, episode.id = step, Path(tmp), "recorded-route-test"
        episode.meta = {"intrinsic_K": None, "extrinsic_cv": None}
        episode.sam, episode.monitor = Mock(), Mock()
        episode.sam.observe.return_value = {}
        episode.monitor.observe.return_value = turn["monitor"]
        episode.command, episode.closures, episode.decisions = None, [], []
        episode.args = SimpleNamespace(refine=False)
        routes = []
        for method, visible, expected in (("direct", True, src), ("sam_box", True, candidate),
                                         ("sam_box", False, src)):
            response = {**turn["direct"], "point_method": method,
                        "box_xyxy": [src[0] - 2, src[1] - 2, src[0] + 2, src[1] + 2]}
            episode.sam.refine.return_value = {"point": {"visible": visible, "uv": candidate}}
            with patch.object(bench, "correction", return_value=(response, {})):
                assert episode.check(observation, depth, False)
            assert episode.command["source_uv"] == expected
            routes.append(episode.decisions[-1]["point_method_used"])
        class SDKTransportFailure(Exception):
            pass
        prior = episode.command
        with patch.object(bench, "correction", side_effect=SDKTransportFailure()):
            assert not episode.check(observation, depth, False)
        assert episode.command is prior and episode.decisions[-1]["status"] == "agent_unavailable"
        assert routes == ["direct", "sam_box", "direct"]
        receipt = dict(seed=370007, step=step, recorded_image=True, mocked_external_services=True,
                       delivered_methods=routes, on_sdk_error=episode.decisions[-1]["status"],
                       kept_previous_command=True)
        (OUT / "feedback-acceptance/callback-routing.json").write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
