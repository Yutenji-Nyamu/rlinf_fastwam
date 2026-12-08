# Running one recorded-condition scene

Use separate policy and simulator environments. Run both shells from the root of this branch. Set `CUDA_VISIBLE_DEVICES` to the allocated physical GPU. In a shared installation, bind the Vulkan renderer to the same approved device. The robot simulation expects the [official assets](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) under the RoboTwin source root. Install them into `vendor/robotwin` following the [RoboTwin project guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html). Keep its task configs and mesh/robot paths together.

In the policy shell, after converting the original weights as described in the [README](../README.md):

```bash
export PYTHONPATH="$PWD/vendor/rlinf:$PWD/vendor/openpi:$PWD/vendor/rpent:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python inference/batched_pi05.py --model-path "$PWD/native" --rlinf-repo "$PWD/vendor/rlinf" \
  --port 18650 --max-batch 1 --metrics "$PWD/run/policy.jsonl"
```

In the simulator shell:

```bash
export ROBOTWIN_ASSETS_PATH="$PWD/vendor/robotwin"
export PYTHONPATH="$PWD/vendor/rpent:$PWD/vendor/rlinf:$PWD/vendor/robotwin:$PWD/inference${PYTHONPATH:+:$PYTHONPATH}"
python inference/size_eval_episode.py --condition A --seeds 384000 \
  --policy-endpoint http://127.0.0.1:18650 --checkpoint sidney-original-e49e2ab \
  --output "$PWD/run/raw"
```

This uses the clean scene, the complete sorting instruction, the two wrist cameras and the head camera. The policy receives three RGB arrays and a 14-dimensional state. `run/raw/seed-384000` includes the actual policy inputs, actions, final success and per-chunk traces. For the production paired benchmark, the [experiment branch](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202) also contains the visual monitor, SAM service, agent and evaluation scheduler.
