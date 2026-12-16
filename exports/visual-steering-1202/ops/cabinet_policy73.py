"""Fixed numerical batch per active prompt route, only for the cabinet step comparison."""
from pathlib import Path
import os
import sys

WIDTH = 16


def padded(inputs, noise):
    import torch
    n = len(noise)
    if not 1 <= n <= WIDTH:
        raise ValueError(n)

    def fill(v):
        if v is None or n == WIDTH:
            return v
        assert len(v) == n
        if isinstance(v, list):
            return v + [v[-1]] * (WIDTH - n)
        return torch.cat((v, v[-1:].expand(WIDTH - n, *v.shape[1:])), dim=0)

    return {k: fill(v) for k, v in inputs.items()}, fill(noise)


def policy(replan):
    from size_policy_service import SizePolicy, batched_pi05
    key = batched_pi05.REQUEST_KEY

    class FixedPolicy(SizePolicy):
        def __init__(self, *args):
            super().__init__(*args)
            original = self.model.predict_action_batch

            def fixed(inputs, **kwargs):
                n = len(self.active_noise)
                batch, self.active_noise = padded(inputs, self.active_noise)
                actions, extra = original(batch, **kwargs)
                assert len(actions) == WIDTH
                return actions[:n], extra
            self.model.predict_action_batch = fixed
            print("Cabinet numerical width", WIDTH, "replan-only", replan, flush=True)

        def _predict_group(self, rows):
            # The RPC receipt echoes the caller. The metrics record the actual model route.
            actual = []
            for row in rows:
                req = dict(row[key], numerical_width=WIDTH)
                if replan and req.get("prompt_route") == ["recenter", "task"]:
                    req["requested_route"] = req["prompt_route"]
                    req["prompt_route"] = ["task"]
                actual.append({**row, key: req})
            answers = super()._predict_group(actual)
            for row, answer in zip(rows, answers, strict=True):
                answer["request"] = row[key]
            return answers

    return FixedPolicy


def serve(replan):
    from size_policy_service import batched_pi05
    batched_pi05.BatchedPi05 = policy(replan)
    batched_pi05.main()


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        replan = sys.argv[2] == "replan"
        del sys.argv[1:3]
        serve(replan)
    else:
        from size_runtime import B, setting, environment
        card, kind, mode, *args = sys.argv[1:]
        assert kind == "policy" and mode in ("normal", "replan")
        cmd = [setting("--pi05-python"), "-uB", str(Path(__file__).resolve()), "serve", mode, *args]
        os.chdir(B / "rpent")
        os.execve(cmd[0], cmd, environment(int(card)))
