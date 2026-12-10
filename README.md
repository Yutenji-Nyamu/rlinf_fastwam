# SidneyXie's multi-task π0.5 on RoboTwin

**SidneyXie trained the model.** This branch archives the runnable inference sources from our RoboTwin implementation. The original checkpoint is [SidneyXie/pi05_robotwin at e49e2ab](https://huggingface.co/SidneyXie/pi05_robotwin/tree/e49e2ab6c11f07511573b67261bd129e88d0a416). The [public byte-preserving mirror](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup) includes the author's configuration, processors, normalization and original model card. The author fine-tuned [LeRobot π0.5 base](https://huggingface.co/lerobot/pi05_base) on [RoboTwin Unified](https://huggingface.co/datasets/lerobot/robotwin_unified).

## What's in this branch

The same runtime serves our 32-row task prompt for `blocks_ranking_size`. The [checkpoint collection](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup) keeps SidneyXie's original weights at the root and the learned task prompt under `prompts/blocks_ranking_size/rows32-step40000/`. See the [prompt replay and policy server commands](environment/RUN.md#32-row-size-ranking-prompt).

- `vendor/lerobot` contains the upstream LeRobot source used to check the original-format checkpoint. `vendor/rlinf` includes our pinned RLinf loader and weight converter. `vendor/openpi` includes the actual OpenPI model and tokenizer code used by the policy. `vendor/rpent`, `vendor/robotwin` and the installed `vendor/robotwin-runtime` and `vendor/rlinf-simulator` packages contain the RPC adapter, simulator and task code. `environment/sources.json` identifies the upstream projects and revisions or file hashes. Packages retain their upstream licenses.
- `environment` records the policy and simulator Python environments separately. Our original evaluation used Linux, NVIDIA H100, Python 3.11.14 in both processes, PyTorch 2.11.0+cu129 in policy and PyTorch 2.7.1 / SAPIEN 3.0.0b1 in simulation. Use the upstream [LeRobot RoboTwin installation guide](https://huggingface.co/docs/lerobot/main/en/robotwin) for CUDA/Vulkan and the official assets. The package lists are inventories of the working environments. CUDA drivers, compiled wheels and bulk mesh assets are installed separately.
- `example/input-0000.npz` contains an actual policy input and its 50 recorded actions. The arrays are `model_head`, `wrists` (left, right), `state`, `head` and `actions`. `example/reference.json` gives the instruction, scene and policy noise seed. `inference/` keeps the real batching and evaluation entry points. Bare inference runs without an online agent.

## Load the original weights and predict

Prepare an isolated Linux policy environment with the dependencies recorded in `environment/policy-packages.txt`, and the OpenPI tokenizer cache. From the root of this branch, install the recorded runtime overlays and run:

```bash
git clone --filter=blob:none https://github.com/huggingface/transformers.git transformers-source
git -C transformers-source checkout dcddb970176382c0fcf4521b0c0e6fc15894dfe0
python tools/restore_overlays.py --apply --upstream-transformers transformers-source
modelscope download --model yutenjiNyamu/SidneyXie-pi05_robotwin-backup --local_dir original
export PYTHONPATH="$PWD/vendor/rlinf:$PWD/vendor/openpi:$PWD/vendor/rpent:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python -m rlinf.utils.ckpt_convertor.openpi.convert lerobot_pi05_to_openpi_rlinf \
  --input-model original --output-model native \
  --source-revision e49e2ab6c11f07511573b67261bd129e88d0a416
python tools/check_tensor_copy.py original/model.safetensors native/model.safetensors
python tools/replay_input.py --native-model native --device cuda
```

`conversion_manifest.json` records the source revision and all 813 model tensors. Conversion removes the leading `model.` in each tensor name, preserves weights and mixed dtypes, and writes the normalization consumed by the policy. For an existing native model, the replay command is sufficient. CPU can be used for a forward-pass check. It has a different random-number backend from the recorded CUDA rollout. We supply the exact original-format tensors in the model mirror.

## Re-run a RoboTwin episode

Make the model service available on a CUDA device, then open a second shell using the simulator environment. Follow [the run commands](environment/RUN.md). The adapter takes three RGB views, a task sentence and 14 robot state values. It predicts 50 absolute 14-dimensional actions with 10 denoising steps. Bare size-ranking evaluation on the original weights reached 72/96 in our recorded paired run. These are our integration results.

Original projects and credits: [LeRobot](https://github.com/huggingface/lerobot), [OpenPI](https://github.com/Physical-Intelligence/openpi), [RLinf](https://github.com/RLinf/RLinf), [RPent](https://github.com/RLinf/RPent), [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin).
