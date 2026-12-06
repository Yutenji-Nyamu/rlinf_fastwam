---
license: mit
tags:
- robotics
- robotwin
- vision-language-action
---

# RoboTwin50 visual-language steering

This snapshot pairs 2,500 expert demonstrations across 50 RoboTwin 2.0 tasks with frame-aligned instructions, visual goals, three camera views, 14-dimensional robot states, and executed actions. The collected split contains individually reviewed natural successes and successful recoveries. Counts and episode lengths are in `index.json`.

## Read an expert example

Extract `expert/robotwin50-expert-visual-v0.1.1.zip`. From the extracted directory, run the included reader with Python 3.11, NumPy, Pillow, h5py and OpenCV installed.

```sh
python read_expert_release.py --task place_bread_skillet --episode 0 --frame 135 --native-zip /path/to/expert/cameras/place_bread_skillet.zip --out sample.png
```

Every task's original three camera streams are included under `expert/cameras/`. The annotation archive contains stage boundaries, fine instructions, projected points, actions, state, calibration provenance and the renderer. The pinned source URLs and archive hashes are in its manifest.

## Read a collected example

Choose an entry in the `collected` list of `index.json`. Read its `trajectory.parquet` with PyArrow. Each row contains the three raw camera views, robot state and executed action. Read the matching row of `frames.jsonl` for the original instruction, fine instruction, stage and guidance. Use `visual_guidance.render_guidance(head_rgb, row["guidance"])` from the expert annotation archive to render the policy input. Each recovered episode starts with the actual replayed prefix and continues with the successful repair. The index gives this boundary in frames.

A circle indicates the current part to grasp or touch. A cross indicates the intended destination or action site. Left-arm guidance is magenta and right-arm guidance is cyan. Screen-edge indicators convey the direction of an offscreen goal.

## Source and attribution

The original RoboTwin 2.0 data was released by Tianxing Chen and collaborators under the MIT license. The bundled archives retain their original content. [RoboTwin 2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [RoboTwin license and copyright](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE) · [Annotation release and reader](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1)
