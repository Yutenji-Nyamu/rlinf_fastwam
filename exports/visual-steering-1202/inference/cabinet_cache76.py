"""Match the complete issued action sequence, never a scene ID alone."""
from functools import lru_cache
import hashlib, json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
INDEX=BASE/'size-ranking-1207/cabinet-priority/controlled-73/preview76/memo.json'

def fingerprint():
    digest=hashlib.sha256()
    for f in ('public/cabinet-train-origin192-v1.json','ops/cabinet_preview75.py',
              'ops/cabinet_cpu_replay.py','inference/cabinet_judge75.py','inference/cabinet_route75.py',
              'inference/size_eval_episode.py','inference/size_screened_reset.py'):
        digest.update((BASE/f).read_bytes())
    return digest.hexdigest()

def key(mode,seed,tape):
    digest=hashlib.sha256(f'{mode}:{seed}:'.encode())
    digest.update(np.asarray(tape,dtype='<f8',order='C').tobytes())
    return digest.hexdigest()

@lru_cache(maxsize=1)
def index():
    if not INDEX.is_file():return {}
    table=json.loads(INDEX.read_bytes())
    return table['answers'] if table['version']==fingerprint() else {}

def lookup(mode,seed,tape,xyz):
    rec=index().get(key(mode,seed,tape))
    if rec is None or not np.array_equal(xyz,rec['entry']):return None
    return rec
