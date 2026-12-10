# Running one recorded-condition scene

## 32-row size-ranking prompt

Prepare the policy environment and convert SidneyXie's checkpoint into `native/` using the [root instructions](../README.md). The ModelScope download into `original/` also contains the task prompt. From this branch's root, replay the same archived three-camera input with the prompt enabled:

```bash
PROMPT="$PWD/original/prompts/blocks_ranking_size/rows32-step40000"
python tools/replay_input.py --native-model "$PWD/native" --prompt-weights "$PROMPT/size_prompt.pt" --device cpu
```

The result contains 50 actions of 14 dimensions. For closed-loop inference, use the policy environment and the GPU allocated to this job:

```bash
export PYTHONPATH="$PWD/vendor/rlinf:$PWD/vendor/openpi:$PWD/vendor/rpent:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python inference/size_policy_service.py --model-path "$PROMPT" --rlinf-repo "$PWD/vendor/rlinf" \
  --port 18650 --max-batch 1 --metrics "$PWD/run/prompt-policy.jsonl"
```

The published prompt manifest resolves `native` from this working directory. In the simulator shell below, use `--checkpoint sorting-p32-40000` and `--output "$PWD/run/prompt"` to label the rollout. The policy server selects the actual weights.

## Original multi-task policy

Use separate policy and simulator environments. Run both shells from the root of this branch. Set `CUDA_VISIBLE_DEVICES` to the allocated physical GPU. In a shared installation, bind the Vulkan renderer to the same approved device. The robot simulation expects the [official assets](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) under the RoboTwin source root. Install them into `vendor/robotwin` following the [RoboTwin project guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html). Keep its task configs and mesh/robot paths together. Place the archived `rlinf-robotwin-runtime 0.1.1` package before the asset checkout on the simulator Python path. The simulator loads RLinf 0.4.0 from `vendor/rlinf-simulator`; the policy process uses its own RLinf source. This supplies the actual `robotwin.assets`, task configs and vector environment imported by the adapter. The installed simulator is also maintained at [RLinf/RoboTwin](https://github.com/RLinf/RoboTwin). The [official asset revision](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/c15cc97be71e35244b6605d2d84c187f8565cc4d) is recorded inside the runtime.

In the policy shell, after converting the original weights as described in the [README](../README.md):

```bash
export PYTHONPATH="$PWD/vendor/rlinf:$PWD/vendor/openpi:$PWD/vendor/rpent:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python inference/batched_pi05.py --model-path "$PWD/native" --rlinf-repo "$PWD/vendor/rlinf" \
  --port 18650 --max-batch 1 --metrics "$PWD/run/policy.jsonl"
```

In the simulator shell:

```bash
export ROBOTWIN_ASSETS_PATH="$PWD/vendor/robotwin"
export PYTHONPATH="$PWD/vendor/robotwin-runtime:$PWD/vendor/rlinf-simulator:$PWD/vendor/rpent:$PWD/vendor/robotwin:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python tools/check_simulator.py --assets "$ROBOTWIN_ASSETS_PATH"
python inference/size_eval_episode.py --condition A --seeds 384000 \
  --policy-endpoint http://127.0.0.1:18650 --checkpoint sidney-original-e49e2ab \
  --output "$PWD/run/raw"
```

This uses the clean scene, the complete sorting instruction, the two wrist cameras and the head camera. The policy receives three RGB arrays and a 14-dimensional state. `run/raw/seed-384000` includes the actual policy inputs, actions, final success and per-chunk traces. For the production paired benchmark, the [experiment branch](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202) also contains the visual monitor, SAM service, agent and evaluation scheduler.
