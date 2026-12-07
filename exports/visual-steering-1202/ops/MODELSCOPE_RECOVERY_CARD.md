---
license: mit
tags:
- robotics
- robotwin
- vision-language-action
---

# RoboTwin50 · Successful recoveries

100 RoboTwin 2.0 simulation episodes across 21 tasks, about 15.8 GB. The policy failed on the original attempt in every episode. We replayed its actual actions to the intervention state, executed a corrective program and recorded native task success. The freeze on 7 December 2026 contains 66,616 physical transitions, comprising 15,181 replayed actions and 51,435 corrective actions. Each transition includes the original head and two wrist RGB images. All 199,848 action-aligned images, all 100 successful programs and their intervention geometries are included here.

| File | Contents |
|---|---|
| `index.json` | Task, seed, frame counts, intervention boundary, annotation source, filenames and hashes |
| `episodes/<task>/seed-<seed>.zip` | Lossless per-action recordings, `steps.jsonl`, and native before/after outcome in `outcome.json` |
| `labels/<task>/seed-<seed>.json.gz` | Frame-indexed instructions, semantic phases, visual point roles and their coordinate image size |
| `annotations.json` | Coverage and source of annotation per episode |
| `provenance/successful-programs.zip` | Recorded teacher programs and available intervention geometry, indexed by task and seed |
| `provenance/terminal-observations.zip` | An additional three-camera observation and 14-D state after the last action for the 99 episodes whose recorder saved it |
| `read_recovery_release.py`, `visual_guidance.py` | Offline reader and the shared point renderer |
| `SHA256SUMS` | SHA-256 for the downloadable data and code |

[View 16 frames of a recovery in one image](./examples/blocks-ranking-size-100062-4x4.png).

## Read one physical action

Download the two Python files and the desired episode ZIP and label file, retaining their relative paths. With Python 3.10+, NumPy and Pillow installed, the example below renders a regrasp during a genuine recovery.

```sh
python read_recovery_release.py . blocks_ranking_size 100062 767 --output recovered-767.png
```

`read_frame` returns the three native RGB views, the pre-action 14-D robot state, the executed 14-D joint/gripper command, the instruction, and the marked head view. Its `raw` dictionary contains the recorded arrays including post-action state, camera matrices and available scene metadata. Row `i` pairs the observation **before** command `i` with that command and its **after**-action success flag. The first corrective command has index `prefix_frames`. The dataset ends at the observed task verdict. In the example, frames 0–478 are the prefix and 479–1453 are the repair.

## How to use the labels

35 episodes are labelled `expert_pipeline_reviewed`. They use the same stage annotation, visual-goal review and renderer as the [expert dataset](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering). The other 65 are labelled `execution_derived`. Their prefix uses the actual online commands. Their repair labels use the recorded corrective instruction, matched tool-action intervals where available, and visible or geometrically grounded goals. The source field lets researchers select either subset. The latter annotations have different granularity and do not have an expert-pipeline review receipt.

The circle denotes the object or part to manipulate. The cross denotes a destination or interaction target. Magenta denotes the left arm and cyan the right. An empty list is valid when no supported point applies. Consult the original online commands in the episode ZIP to compare what the policy was shown with the release labels. A frame with no positional cue can still carry a useful instruction and executed action.

All 66,616 label/action indices were checked. At four positions per trajectory, the exported raw records matched the acquisition files byte for byte. Four marked examples were compared with the original training tables and matched pixel for pixel. The reviewed subset contains 17,340 frames. The execution-derived subset contains 49,276 frames, including 17,497 repair actions attributable to a named step in a matching execution trace.

For `lift_pot/100015`, the environment recorded the final successful action and its resulting state before the process exited. Its last pre-action RGB triplet is present; the extra post-terminal triplet was not recorded.

## 来源

这批数据只收录原策略真实失败、实际执行修复、最终由 RoboTwin 原生判定成功的回合。原前缀和纠正动作连续记录，三相机图像逐动作保存。可按任务和种子分别下载，自带离线读取与画点代码。仿真环境与任务来自 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)，执行与标注工具见[项目源码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202)。
