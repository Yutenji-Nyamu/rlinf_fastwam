"""Export unmarked initial RGBs and first-close observations from fixed clean experts."""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from relabel_g2 import eef_to_tcp


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    src = next(s for s in json.loads(args.manifest.read_text())["sources"] if s["name"] == "blocks_ranking_size")
    keys = src["native_keys"]
    observations = []
    selected = range(0, 50, 3)
    sheet = Image.new("RGB", (4 * 240, ((len(selected)+3)//4)*198), (25, 30, 35))
    pen = ImageDraw.Draw(sheet)
    with zipfile.ZipFile(src["native_archive"]) as archive:
        for i, ep in enumerate(selected):
            file = src["native_file_template"].format(episode_index=ep)
            with h5py.File(io.BytesIO(archive.read(file)), "r") as h5:
                with Image.open(io.BytesIO(np.asarray(h5[keys["head_rgb"]][0]).tobytes())) as raw:
                    width, height = raw.size
                    thumb = raw.convert("RGB").resize((240, 180))
                x, y = i%4*240, i//4*198
                sheet.paste(thumb, (x, y))
                pen.text((x+4,y+181), f"official {ep}",fill="white")
                events = []
                for arm in ("left","right"):
                    grip = np.asarray(h5[keys[arm + "_gripper"]]).reshape(-1)
                    closes = np.flatnonzero((grip[:-1]>.5) & (grip[1:]<=.5))+1
                    if len(closes):
                        events.append((int(closes[0]), arm))
                t, arm = min(events)
                pose = np.asarray(h5[keys[arm+"_endpose"]][t:t+1])
                xyz = eef_to_tcp(pose,src["event_position"]["translation_from_recorded_eef_local_m"])[0,:3]
                cam = h5[keys["extrinsic_cv"]][t] @ np.r_[xyz,1.]
                pix = h5[keys["intrinsic_cv"]][t] @ cam
                uv = pix[:2]/pix[2]*[320/width,240/height]
                observations.append(dict(episode=ep, action=t, boundary=((t+49)//50)*50, arm=arm, close_uv=uv.tolist()))
    sheet.save(args.out/"official-blind.jpg",quality=90)
    (args.out/"expert-observations.json").write_text(json.dumps(observations,indent=2))
    print("clean experts",len(observations))


if __name__ == "__main__":
    main()
