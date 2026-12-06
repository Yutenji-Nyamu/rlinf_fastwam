"""Execute the remaining stage selected by the installed official task on this live intervention."""
import json
from pathlib import Path


def recover(primitives):
    stage=json.loads(Path(__file__).with_suffix('.json').read_bytes())['official_stage']
    return primitives.run_expert_stage(**stage)
