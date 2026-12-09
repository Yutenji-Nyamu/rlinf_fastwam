"""Read one archived RoboTwin sorting frame, its three cameras, and existing supervision."""
import json
from pathlib import Path
from zipfile import ZipFile

def read_frame(folder, pool, scene, frame):
    from io import BytesIO
    import pyarrow.parquet as pq
    from PIL import Image
    folder=Path(folder)
    rows=(json.loads(s) for s in (folder/"manifest.jsonl").read_text(encoding="utf-8").splitlines())
    record=next(r for r in rows if r["pool"]==pool and r["scene"]==scene)
    if not 0<=frame<record["frames"]:
        raise IndexError(frame)
    with ZipFile(folder/record["archive"]) as archive:
        with archive.open("episode.parquet") as stream:
            parquet=pq.ParquetFile(stream)
            start=0
            for group in range(parquet.num_row_groups):
                length=parquet.metadata.row_group(group).num_rows
                if frame<start+length:
                    row=parquet.read_row_group(group).slice(frame-start,1).to_pylist()[0]
                    break
                start+=length
        views={}
        for column in list(row):
            if column.startswith("observation.images."):
                views[column.rsplit(".",1)[1]]=Image.open(BytesIO(row.pop(column)["bytes"])).convert("RGB")
        with archive.open("labels.jsonl") as labels:
            annotation=next(json.loads(line) for index,line in enumerate(labels) if index==frame)
    return dict(images=views,record=row,label=annotation,eligible=any(a<=frame<b for a,b in record["spans"]))
