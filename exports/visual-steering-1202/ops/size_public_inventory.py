"""Measure publicly retrievable weight bytes and the single-task archives by representation."""
from datetime import datetime
import io
import json
from pathlib import Path
import zipfile

from modelscope_archive import B, HUB, RELEASE
from publish_size_subtasks import OUT, STAGE, VIEW_COLUMNS

def main():
    import h5py
    import numpy as np
    import pyarrow.parquet as pq
    import requests
    from PIL import Image
    from modelscope.hub.api import HubApi
    s=requests.Session()
    s.trust_env=False
    model="yutenjiNyamu/SidneyXie-pi05_robotwin-backup"
    api=HubApi(endpoint=HUB)
    entries=[f for f in api.get_model_files(model,recursive=True,use_cookies=False) if f["Type"]!="tree"]
    weights=next(f for f in entries if f["Path"]=="model.safetensors")
    url=f"{HUB}/models/{model}/resolve/master/model.safetensors"
    with s.get(url,headers={"Range":"bytes=0-7","Accept-Encoding":"identity"},stream=True,timeout=(12,35)) as resp:
        resp.raise_for_status()
        body=next(resp.iter_content(8))
        response=dict(status=resp.status_code,content_range=resp.headers.get("Content-Range"),
                      content_length=resp.headers.get("Content-Length"),safetensors_header_bytes=int.from_bytes(body,"little"))
        if len(body)!=8 or not 8<response["safetensors_header_bytes"]<2**25:
            raise ValueError(response)
    upstream=json.loads((B/"results/sidney-original-modelscope.json").read_bytes())
    assert weights["Sha256"]==upstream["model_sha256"]
    src=next(row for row in json.loads((OUT/"marked/source_manifest.json").read_bytes())["sources"] if row["name"]=="blocks_ranking_size")
    archive=Path(src["native_archive"])
    with zipfile.ZipFile(archive) as z:
        hname=next(n for n in z.namelist() if n.endswith("/episode0.hdf5"))
        with h5py.File(io.BytesIO(z.read(hname)),"r") as h:
            native=h["observation/head_camera/rgb"][0].tobytes()
    native_img=Image.open(io.BytesIO(native))
    views={}
    native_array=np.asarray(native_img.convert("RGB"))
    for name in ("raw","marked"):
        f=STAGE/name/"data/chunk-000/episode_000000.parquet"
        objs=next(pq.ParquetFile(f).iter_batches(batch_size=1,columns=list(VIEW_COLUMNS))).to_pylist()[0]
        images=[Image.open(io.BytesIO(objs[col]["bytes"])) for col in VIEW_COLUMNS]
        from PIL import Image as PILImage
        raw_image=np.asarray(images[0].convert("RGB"))
        resized={method.name:np.asarray(native_img.convert("RGB").resize(images[0].size,method)) for method in
                 (PILImage.Resampling.NEAREST,PILImage.Resampling.BILINEAR,PILImage.Resampling.BICUBIC)}
        try:
            import cv2
            decoded=cv2.cvtColor(cv2.imdecode(np.frombuffer(native,dtype=np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            resized["OPENCV_LINEAR"]=cv2.resize(decoded,images[0].size,interpolation=cv2.INTER_LINEAR)
            bgr=np.ascontiguousarray(resized["OPENCV_LINEAR"][...,::-1])
            ok,jpeg=cv2.imencode(".jpg",bgr)
            if ok:resized["OFFICIAL_OPENCV_READER"]=cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
        except ImportError:pass
        views[name]=dict(first_head_resize_mae={k:round(float(np.abs(v.astype(float)-raw_image).mean()),5) for k,v in resized.items()},codecs=[i.format for i in images],size=images[0].size,
                         head_equals_decoded_hdf5=np.array_equal(raw_image,native_array))
    files=[f for f in STAGE.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    sections={k:sum(x.stat().st_size for x in files if x.relative_to(STAGE).parts[0]==k) for k in ("raw","marked","labels")}
    release=sum(f.stat().st_size for f in files)
    result=dict(time=datetime.now().astimezone().isoformat(timespec="minutes"),
                model=dict(repo=model,files=len(entries),total=sum(int(f["Size"]) for f in entries),small_files={f["Path"]:int(f["Size"]) for f in entries if int(f["Size"])<200},
                           weights_bytes=int(weights["Size"]),sha256=weights["Sha256"],download=url,probe=response),
                dataset=dict(original_zip=archive.stat().st_size,original_revision=src["provenance"]["revision"],
                             original_head_codec=native_img.format,original_head_dimensions=native_img.size,
                             sections=sections,other=release-sum(sections.values()),files=len(files),total=release,
                             views=views,ratio=release/archive.stat().st_size))
    (B/"results/size-public-inventory.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":
    main()
