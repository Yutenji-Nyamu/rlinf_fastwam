# RoboTwin50 expert visual and language annotations

Version 0.1.1 contains the added stage instructions and visual targets for all 2,500 RoboTwin 2.0 expert trajectories, 50 per task. All 2,500 episodes passed the current rendering review. Each of their 549,787 frames has a prompt mapping, its active visual marks, a 14-dimensional joint state and the next action. The 18.09 MiB ZIP contains the annotations and numeric trajectories. The separate 44.25 MiB Parquet example contains three camera views of a complete trajectory. The reader reconstructs the other camera views from 50 pinned official archives totaling 23,780,715,316 bytes (22.15 GiB). The complete converted three-camera training source on the server occupies 134.6 GiB. [Release assets](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1)

## Try one real input

Download the versioned `robotwin50-expert-visual-v*.zip` and `example-place_bread_skillet-000000.parquet` from the same release. Extract the ZIP, open that directory and run the following with Python 3.11, NumPy, Pillow and PyArrow installed. The command prints the task, current instruction, state and action, then writes the head image with the same markers used for training. Both wrist images are also available through `read_frame`.

```sh
python read_expert_release.py --parquet /path/to/example-place_bread_skillet-000000.parquet --frame 135 --out sample.png
```

The complete example is the bread-into-skillet trajectory. Compare your output with the `example-marked.png` Release asset. For any other task, `--download-native` fetches its original camera archive once and verifies the SHA-256 in `manifest.json`. For an existing download use `--native-zip`. These options use h5py and OpenCV to reproduce the original decoder, resizing and JPEG conversion. [Pinned upstream converter](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/policy/pi0/scripts/process_data.py)

```sh
python read_expert_release.py --task place_empty_cup --episode 0 --frame 25 --download-native ./rgb-cache --out cup.png
```

## Data layout

| File | Contents |
|---|---|
| `manifest.json` | All 50 tasks, their original IDs, frame counts, review status, source archive hashes and camera-frame alignment |
| `tasks/<task>.zip/episode_NNNNNN/label.json` | Inclusive stage boundaries, current instruction, acting arms, confirmed actions and semantic point definitions |
| `…/qpos.npz` | `state[T,14]`, `action[T,14]` and `native_frame[T]` mapping to the RGB frames in the upstream HDF5 |
| `…/frames.json` | Per-frame rows `[stage_index,prompt_index,guidance_index]`, plus the complete prompt and guidance dictionaries for this episode |
| `visual_guidance.py` | The shared inference and training renderer. Source is a disc, destination or interaction target is a cross. Left is magenta and right is cyan. A boundary symbol gives the direction of an offscreen point. |

`manifest.json` records the number of frames and acceptance for each original episode. This is an expert-data snapshot. The separately collected natural runs and successful repairs will be reviewed and released with their own provenance.

## Attribution

Original demonstrations by the RoboTwin 2.0 authors, dataset card license MIT. Original camera frames, expert actions and task identities are credited to RoboTwin. Derived annotations, alignment and prompts are provided by the instruction-following project. The portable renderer retains its original source header. [RoboTwin dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [RoboTwin source](https://github.com/RoboTwin-Platform/RoboTwin)
