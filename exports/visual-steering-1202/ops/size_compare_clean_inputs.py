"""Compare the canonical training and native camera encoding on matching physical frames."""
from io import BytesIO
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np
from openpi_client.image_tools import resize_with_pad
from PIL import Image
import pyarrow.parquet as pq

from size_native_rgb import native_rgb
from size_runtime import OUT


def rgb(data):
    with Image.open(BytesIO(bytes(data))) as im:
        return np.array(im.convert("RGB"))


def main():
    marked=OUT/"marked"
    src=next(x for x in json.loads((marked/"source_manifest.json").read_bytes())["sources"] if x["name"]=="blocks_ranking_size")
    root=Path(src["canonical_root"])
    cams={"head_camera":"observation.images.cam_high","left_camera":"observation.images.cam_left_wrist",
          "right_camera":"observation.images.cam_right_wrist"}
    records=[]
    with zipfile.ZipFile(src["native_archive"]) as z:
        for ep in (0,5,10,15,20,25,31,35,43,49):
            suffix=f"episode_{ep:06}"
            index=np.load(marked/"geometry"/f"{suffix}.npz")["canonical_native_indices"]
            source=pq.read_table(root/f"data/chunk-000/{suffix}.parquet",columns=list(cams.values()))
            with h5py.File(BytesIO(z.read(src["native_file_template"].format(episode_index=ep)))) as native:
                for t in (0,len(index)//2,len(index)-1):
                    for cam,col in cams.items():
                        value=source[col][t].as_py()
                        before=rgb(value["bytes"] if value["bytes"] is not None else (root/value["path"]).read_bytes())
                        bits=native[f"observation/{cam}/rgb"][int(index[t])]
                        orig=native_rgb(bits)
                        a=resize_with_pad(before,224,224)
                        b=resize_with_pad(orig,224,224)
                        delta=abs(a.astype("int16")-b.astype("int16"))
                        generic=resize_with_pad(rgb(bits),224,224)
                        generic_delta=abs(a.astype("int16")-generic.astype("int16"))
                        records.append(dict(episode=ep,frame=t,camera=cam,mean_abs=float(delta.mean()),
                                            generic_decoder_mean=float(generic_delta.mean()),
                                            fraction_within_3=float((delta<=3).mean())))
    report=dict(n=len(records),episodes=10,cameras=3,frames_per_episode=3,output_hw=[224,224],
                mean_abs_255=float(np.mean([v["mean_abs"] for v in records])),
                fraction_within_3=float(np.mean([v["fraction_within_3"] for v in records])),
                generic_decoder_mean=float(np.mean([r["generic_decoder_mean"] for r in records])),
                generic_decoder_worst=max(r["generic_decoder_mean"] for r in records),
                max_frame_mean_abs=max(v["mean_abs"] for v in records),samples=records)
    (OUT/"size-clean-camera-match.json").write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!="samples"})


if __name__=="__main__":
    main()
