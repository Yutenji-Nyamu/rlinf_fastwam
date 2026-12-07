"""Run genuine SAM on archived, unmarked agent observations before scoring."""
import argparse
import json
import sys
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_block_vision import SizeBlockVision, bootstrap_size_boxes, make_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--agent-boxes", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(args.agent_boxes.read_text()) if args.agent_boxes else {}
    model = make_predictor(args.checkpoint, args.device)
    records, images, dt = [], [], []
    with torch.inference_mode():
        for case in sorted(args.rollouts.glob("seed-*")):
            p = case / "policy"
            if not (p / "initial-head.png").is_file() or not (p / "chunk-000.json").is_file():
                continue
            seed = int(case.name.split("-")[-1])
            source = [i for i in json.loads((p/"chunk-000.json").read_text())["request"]["guidance"]["event_points"] if i["kind"]=="source"]
            if len(source) != 1:
                continue
            rgb = np.asarray(Image.open(p/"initial-head.png").convert("RGB"))
            u,v = source[0]["uv"]
            h,w = rgb.shape[:2]
            d = round(.074*w)
            b = [max(0,u-d),max(0,v-d),min(w,u+d),min(h,v+d)]
            start = monotonic()
            item = SizeBlockVision(model).observe(rgb, {"large":b})["large"]
            direct_box = boxes.get(str(seed))
            independent = SizeBlockVision(model).observe(rgb, {"large":direct_box})["large"] if direct_box else None
            vision = SizeBlockVision(model)
            bootstrap = bootstrap_size_boxes(rgb)
            initial = vision.observe(rgb, bootstrap)
            dt.append(monotonic()-start)
            track = []
            for k in (0,1,2):
                img = p/f"chunk-{k:03d}-after-head.png"
                if img.is_file():
                    track.append(vision.observe(np.asarray(Image.open(img).convert("RGB"))))
            records.append(dict(seed=seed, agent_uv=[u,v], click_box=b, click_box_sam=item,
                           agent_box=direct_box, agent_box_sam=independent, visual_boxes=bootstrap,
                           initial=initial, following=track))
            images.append((seed, rgb))
    # Blind RGB grid for independent box prompts and target references.
    for lo in range(0,len(images),6):
        part=images[lo:lo+6]
        canvas=Image.new("RGB",(640,260*((len(part)+1)//2)),"white")
        draw=ImageDraw.Draw(canvas)
        for j,(seed,img) in enumerate(part):
            x,y=(j%2)*320,(j//2)*260
            canvas.paste(Image.fromarray(img),(x,y))
            draw.text((x+6,y+241),f"seed {seed}  | original 320 x 240",fill="black")
        canvas.save(args.out/f"raw-{lo}.png")
    payload={"model":"facebookresearch/sam2 SAM 2.1 Hiera tiny","device":args.device,
        "median_s_three_initial_calls":float(np.median(dt)) if dt else None,"records":records}
    (args.out/"sam-raw.json").write_text(json.dumps(payload))
    print(json.dumps({"n":len(records),"usable_click_box_sam":sum(r["click_box_sam"]["visible"] for r in records),
                      "usable_independent_boxes":sum(bool(r["agent_box_sam"] and r["agent_box_sam"]["visible"]) for r in records),
                      "all_three_bootstrap":sum(all(i["visible"] for i in r["initial"].values()) for r in records)}))

if __name__=="__main__":
    main()
