"""Read the reviewed paired evaluation protocol exactly as published."""
import hashlib
import json
from pathlib import Path
import sys

PROTOCOL = "official96-training-seen-v2"
MANIFEST_SHA256 = "54e8c916b4e43eaca1fd425b36b1ca00901d1d995a3c7fd62eebb029623a760f"


def validate(bank):
    digest = hashlib.sha256(json.dumps(bank, sort_keys=True).encode()).hexdigest()
    if bank.get("protocol") != PROTOCOL or digest != MANIFEST_SHA256:
        raise ValueError("Expected the published and reviewed size-ranking seed/instruction assignments")


if __name__ == "__main__":
    bank = json.loads(Path(sys.argv[1]).read_bytes())
    validate(bank)
    print(f"{bank['protocol']}  {len(bank['seeds'])} scenes  {bank['sha256']}")
