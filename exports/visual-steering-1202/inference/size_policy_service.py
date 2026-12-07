"""Use the accepted batched H50 service for both arms and for fitted checkpoints."""
import sys
import time
from pathlib import Path
import batched_pi05


class SizePolicy(batched_pi05.BatchedPi05):
    def __init__(self, model_path, *args):
        started = time.monotonic()
        if not (Path(model_path)/"size_policy.json").is_file():
            super().__init__(model_path,*args)
            return
        from size_prompts import resolve_policy, load_policy_prompts
        base, prompts = resolve_policy(model_path)
        print(f"Building the base policy runtime for {model_path.name}", flush=True)
        super().__init__(base,*args)
        print(f"Loading {prompts.name} ({prompts.stat().st_size} bytes) at {time.monotonic()-started:.1f}s", flush=True)
        load_policy_prompts(self.model,prompts)
        print(f"Checkpoint copied into the policy at {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    batched_pi05.BatchedPi05=SizePolicy
    batched_pi05.main()
