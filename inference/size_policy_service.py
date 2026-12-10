"""Use the accepted batched H50 service for both arms and for fitted checkpoints."""
import json
import time
from pathlib import Path
import batched_pi05


class SizePolicy(batched_pi05.BatchedPi05):
    def __init__(self, model_path, *args):
        started = time.monotonic()
        model_path = Path(model_path)
        manifest = model_path / "size_slots.json"
        self.bank_keys = None
        if manifest.is_file():
            from size_prompts import load_slot_bank
            spec = json.loads(manifest.read_bytes())
            super().__init__(Path(spec["base_model"]), *args)
            load_slot_bank(self.model, model_path, spec)
            self.bank_keys = frozenset(spec["tables"])
            return
        if not (model_path/"size_policy.json").is_file():
            super().__init__(model_path,*args)
            return
        from size_prompts import resolve_policy, load_policy_prompts
        base, prompts = resolve_policy(model_path)
        print(f"Building the base policy runtime for {model_path.name}", flush=True)
        super().__init__(base,*args)
        print(f"Loading {prompts.name} ({prompts.stat().st_size} bytes) at {time.monotonic()-started:.1f}s", flush=True)
        load_policy_prompts(self.model,prompts)
        print(f"Checkpoint copied into the policy at {time.monotonic()-started:.1f}s", flush=True)


    def _predict_group(self, rows):
        if self.bank_keys is None:
            if any("prompt_route" in row[batched_pi05.REQUEST_KEY] for row in rows):
                raise ValueError("A switchable request requires a size_slots.json bank")
            return super()._predict_group(rows)
        from size_prompts import use_prompt_route
        grouped = {}
        for i,row in enumerate(rows):
            route = tuple(row[batched_pi05.REQUEST_KEY].get("prompt_route", ["task"]))
            if not route or route[-1] != "task" or any(key not in self.bank_keys for key in route):
                raise ValueError(f"Unavailable prompt route {route!r}")
            grouped.setdefault(route, []).append((i,row))
        answers = [None] * len(rows)
        for route,members in grouped.items():
            with use_prompt_route(route):
                values = super()._predict_group([row for _,row in members])
            for (i,_),value in zip(members, values, strict=True):
                answers[i] = value
        return answers


if __name__ == "__main__":
    batched_pi05.BatchedPi05=SizePolicy
    batched_pi05.main()
