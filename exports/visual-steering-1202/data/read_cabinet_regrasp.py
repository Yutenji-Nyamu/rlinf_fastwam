"""Read portable drawer pool paths. No simulator or model dependencies."""
from pathlib import Path
import json

def windows(root=None):
    root=Path(root or Path(__file__).resolve().parent).resolve()
    pools=json.loads((root/"manifest.json").read_bytes())
    for rows in pools.values():
        for row in rows:
            assert row["root"] in ("raw","recovery")
            row["root"]=str(root/row["root"])
    return pools

if __name__=="__main__":
    import pyarrow.parquet as pq
    data=windows()
    for tag,rows in data.items():
        for i,r in enumerate(rows):
            f=Path(r["root"])/f"data/chunk-000/episode_{i:06d}.parquet"
            size=pq.ParquetFile(f).metadata.num_rows
            assert all(0<=lo<hi<=size for lo,hi in r["spans"])
        print(tag,len(rows),sum(b-a for r in rows for a,b in r["spans"]))
    Path("windows.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
