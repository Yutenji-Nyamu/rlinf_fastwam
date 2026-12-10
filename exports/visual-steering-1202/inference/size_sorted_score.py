"""Scalar equivalent of the native blocks_ranking_size success predicate."""
import hashlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
from types import MethodType

def signature(task):
    return hashlib.sha256(inspect.getsource(type(task).check_success).encode()).hexdigest()

def scalar_success(self):
    if not (self.is_left_gripper_open() and self.is_right_gripper_open()):
        return False
    a = self.block1.get_pose().p
    b = self.block2.get_pose().p
    c = self.block3.get_pose().p
    return (a[0] < b[0] < c[0]
            and abs(float(a[0]-b[0])) < .13 and abs(float(a[1]-b[1])) < .03
            and abs(float(b[0]-c[0])) < .13 and abs(float(b[1]-c[1])) < .03)

@lru_cache(maxsize=1)
def production_choice():
    f=Path(__file__).resolve().parents[1]/"size-ranking-1207/sorting-execution-choice.json"
    return json.loads(f.read_bytes()) if f.is_file() else {}

def apply_verified(task):
    choice=production_choice()
    if choice.get("scalar") and signature(task)==choice.get("score_source"):
        enable(task)
        return True
    return False

def enable(task):
    task.check_success = MethodType(scalar_success,task)
