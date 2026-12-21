"""Emit GAR recovery data as JSONL in the policy environment for the CPU-only replayer.
Usage: python pool140_extract.py JOBS > recoveries.jsonl (local audit only).
"""
import numpy as np, json,sys,yaml,pyarrow.parquet as pq
from pathlib import Path
jobs=Path(sys.argv[1])
def episodes():
    for k in ("retry75", "placement75", "prevent113", "reopen113"):
        cfg=yaml.safe_load(max((jobs / f"slot2-{k}-256-adamw").glob("launches/*/resolved.yaml")).read_text())
        m=json.loads(Path(cfg['data']['size_manifest']).read_bytes())
        for i,r in enumerate(m['recovery']):
            root=Path(r["root"])
            meta=json.loads((root / "annotations" / f"episode_{i:06d}.json").read_bytes())
            a,b=meta['spans'][0]
            z=pq.ParquetFile(root/f'data/chunk-000/episode_{i:06d}.parquet').read(columns=['action','observation.state'],use_threads=False)
            cmd=np.array(z['action'].to_pylist(),float)
            ini=np.array(z['observation.state'][a].as_py(),float)
            yield k,i,meta,a,b,cmd,ini

if __name__=='__main__':
    for k,i,m,a,b,c,q in episodes():
        print(json.dumps([k, i, m, a, b, c.tolist(), q.tolist()]))
