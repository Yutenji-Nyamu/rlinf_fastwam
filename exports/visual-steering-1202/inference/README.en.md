# Visual Guidance for RoboTwin π0.5

Use this interface to send an acting arm, grasp point, release point, and task instruction to the existing Sidney RoboTwin π0.5 policy. The policy keeps its three RGB cameras, absolute QPOS14 actions, H50/M10 inference, and checkpoint normalization.

## Send Guidance

Use the configured RPent/RoboTwin deployment with the accepted converted Sidney checkpoint. On RPent `d712902`, select `--am-backend pi05`; the accepted older deployment uses `--vla-backend pi05`.

The following tool-call sketch uses points selected from the current original head image. Set `acting_arm` to `left` or `right`, and use `[u, v] = [column, row]` in original pixels. Include the acting arm, target object, and destination in `complete_instruction`.

```python
pi05_act(
    chunks=1,
    instruction=complete_instruction,
    guidance={
        "arm": acting_arm,
        "grasp": grasp_uv,
        "release": release_uv,
        "frame_id": source_frame_id,
    },
)
```

The tool paints a filled grasp disc and a release plus on a copy of the head image: magenta for the left arm, cyan for the right. Wrist images and robot state stay unchanged. Pass the original grasp and release coordinates on every H50 call for the same grasp-release substep, retaining the original grasp point after grasping. Select new points from the current observation only when starting or revising the substep. This marker interface follows [GR00T 2, Appendix G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102).

Default marker dimensions use a 640×480 reference: disc radius 6, plus half-length 10, and line width 3 pixels. They scale with the smaller image-size ratio and round to whole pixels, giving 3/5/2 at 320×240. Coordinates always remain in the original image. Explicit renderer size arguments remain literal original-image pixels. The input receipt records the actual rendered dimensions.

`RPENT_PI05_GUIDANCE_MODE` selects the planner instructions: `visual` includes point guidance, and `language` requests complete text instructions. For a text-only policy call, pass `instruction` and omit `guidance`. Omitting both preserves the native task text and original images; the legacy `prompt` argument remains log-only.

## Inspect the Inputs and Result

Set `RPENT_PI05_INPUT_RECORD_DIR` to the run's `policy_inputs` directory before starting the policy service. Each RPC call saves an NPZ with the received head image, wrist images, and state, plus JSON with the effective instruction and guidance metadata. These are the inputs before model preprocessing. Environment observation captures retain the original scene images.

The one-call integration check executes one H50 chunk, observes the result, and records `finish`. Read the environment's `eval_success` field for task success. Server CPU validation passed 33 checks on the accepted branch, including marker scaling, and 106 affected checks on the latest branch. The real-agent check retains `gpt-6.1-sol / xhigh`.

[Design and launch details](INFERENCE_DESIGN.md) · [Research notes](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)
