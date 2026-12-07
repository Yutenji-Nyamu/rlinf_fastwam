"""Use the accepted batched H50 service for both arms and for fitted checkpoints."""
import sys
from pathlib import Path
import batched_pi05


class SizePolicy(batched_pi05.BatchedPi05):
    def __init__(self, model_path, *args):
        if not (Path(model_path)/"size_policy.json").is_file():
            super().__init__(model_path,*args)
            return
        from size_prompts import resolve_policy, load_policy_prompts
        base, prompts = resolve_policy(model_path)
        super().__init__(base,*args)
        load_policy_prompts(self.model,prompts)


if __name__ == "__main__":
    batched_pi05.BatchedPi05=SizePolicy
    batched_pi05.main()
