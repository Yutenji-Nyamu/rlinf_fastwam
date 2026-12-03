"""Compare old/new shared markers at actual 224 model input using real images.

Use --backend openpi on the server for ResizeImages, Observation.from_dict,
and the actual preprocess_observation_pytorch(train=False) model input path.
--backend pillow is a local layout preview with the same resize/pad geometry.
The default final view has two columns; --profiles candidates is for review.
Profile constants are changed only in this preview process, never on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import visual_guidance as renderer


PROFILES = {
    "old": (6, 10, 3, 0),
    "2x_plain": (12, 20, 7, 0),
    "2x_outline": (12, 20, 7, 5),
    "larger_outline": (14, 24, 9, 5),
}
PREPROCESS_RECEIPTS = []


def resize224(rgb: np.ndarray, backend: str, tensor_path: Path | None = None) -> np.ndarray:
    if backend in {"openpi", "torch"}:
        os.environ["JAX_PLATFORMS"] = "cpu"
        import torch
        from openpi import transforms
        from openpi.models import model
        from openpi.models_pytorch.preprocessing_pytorch import preprocess_observation_pytorch

        # Sidney's ModelTransformFactory includes ResizeImages before the
        # PyTorch Observation normalization and final model preprocessing.
        data = {"image": {key: rgb for key in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")}}
        if backend == "openpi":
            data = transforms.ResizeImages(224, 224)(data)
        before = {key: list(image.shape) for key, image in data["image"].items()}
        data["image"] = {key: torch.from_numpy(np.asarray(image).copy())[None] for key, image in data["image"].items()}
        data.update(
            state=torch.zeros((1, 32)),
            image_mask={key: torch.ones(1, dtype=torch.bool) for key in data["image"]},
        )
        observation = model.Observation.from_dict(data)
        prepared = preprocess_observation_pytorch(observation, train=False)
        tensor = prepared.images["base_0_rgb"].detach().cpu()
        if tensor.shape[1] == 3:
            tensor = tensor.permute(0, 2, 3, 1)
        array = tensor[0].numpy()
        if array.shape != (224, 224, 3) or not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"Unexpected actual model image: {array.shape} / {array.dtype}")
        if tensor_path:
            np.save(tensor_path, array)
        modules = (transforms.ResizeImages, model.Observation.from_dict, preprocess_observation_pytorch)
        PREPROCESS_RECEIPTS.append({
            "backend": backend,
            "native_shape": list(rgb.shape), "before_model_preprocess": before,
            "after_model_preprocess": list(array.shape), "dtype": str(array.dtype),
            "range": [float(array.min()), float(array.max())],
            "normalized_tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "tensor_file": tensor_path.name if tensor_path else None,
            "sources": [{"callable": obj.__qualname__, "path": inspect.getsourcefile(obj),
                         "source_sha256": hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()} for obj in modules],
        })
        return np.rint(np.clip((array + 1.0) * 127.5, 0, 255)).astype(np.uint8)
    height, width = rgb.shape[:2]
    ratio = max(width / 224, height / 224)
    new_h, new_w = int(height / ratio), int(width / ratio)
    result = np.zeros((224, 224, 3), dtype=np.uint8)
    y, x = (224 - new_h) // 2, (224 - new_w) // 2
    result[y:y + new_h, x:x + new_w] = np.asarray(
        Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("openpi", "torch", "pillow"), default="openpi")
    parser.add_argument("--profiles", choices=("final", "candidates"), default="final")
    parser.add_argument("--training-parquet", type=Path)
    parser.add_argument("--training-frame0", type=Path)
    parser.add_argument("--training-frame58", type=Path)
    parser.add_argument("--agent-image", type=Path)
    parser.add_argument("--agent-guidance-json", type=Path)
    args = parser.parse_args()
    public = args.asset_root / "public"
    examples = json.loads((public / "examples-a2b-episode0.json").read_text(encoding="utf-8"))
    if args.backend != "pillow" and not (args.training_parquet or (args.training_frame0 and args.training_frame58)):
        parser.error("Exact model previews require canonical Parquet or both original training PNGs")
    canonical_images = None
    if args.training_parquet:
        import pyarrow.parquet as pq
        canonical_images = pq.read_table(args.training_parquet, columns=["observation.images.cam_high"])["observation.images.cam_high"]
    montage = None if canonical_images is not None or (args.training_frame0 and args.training_frame58) else Image.open(public / "data-example-left.jpg").convert("RGB")
    inputs = []
    for row, frame, supplied in ((0, 0, args.training_frame0), (1, 58, args.training_frame58)):
        if canonical_images is not None:
            rgb = np.asarray(Image.open(io.BytesIO(canonical_images[frame].as_py()["bytes"])).convert("RGB"))
        else:
            rgb = np.asarray(Image.open(supplied).convert("RGB")) if supplied else np.asarray(
                montage.crop((0, row * 504 + 24, 640, row * 504 + 504)))
        guidance = next(item for item in examples["frames"] if item["frame"] == frame)["visual_label"]["guidance"]
        label = f"A2B ep0 frame {frame}" + (" / original" if supplied or canonical_images is not None else " / JPEG preview")
        inputs.append((label, rgb, guidance))
    agent_label = json.loads((args.agent_guidance_json or public / "agent-wiring-evidence.json").read_text())
    inputs.append((
        "Actual agent scene / original PNG",
        np.asarray(Image.open(args.agent_image or public / "agent-original-head.png").convert("RGB")),
        agent_label.get("guidance", agent_label),
    ))
    font = None
    for face in ("DejaVuSans.ttf", "Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            font = ImageFont.truetype(face, 15)
            break
        except OSError:
            pass
    font = font or ImageFont.load_default()
    profiles = PROFILES if args.profiles == "candidates" else {key: PROFILES[key] for key in ("old", "2x_outline")}
    canvas = Image.new("RGB", (len(profiles) * 240 + 16, len(inputs) * 270 + 76), "#f1f3f5")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 8), "224 x 224 policy-view comparison / " + args.backend, fill="black", font=font)
    measurements = {"resize_backend": args.backend, "reference_wh": [640, 480], "rows": []}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row, (label, rgb, guidance) in enumerate(inputs):
        y = 52 + row * 270
        draw.text((16, y), label, fill="black", font=font)
        row_record = {"label": label, "native_wh": [rgb.shape[1], rgb.shape[0]], "profiles": {}}
        for column, (name, profile) in enumerate(profiles.items()):
            (renderer.GRASP_RADIUS_PX, renderer.RELEASE_HALF_LENGTH_PX,
             renderer.RELEASE_WIDTH_PX, renderer.OUTLINE_PX) = profile
            dimensions = renderer._marker_dimensions(rgb.shape)
            marked = renderer.render_guidance(rgb, guidance)
            cell = resize224(marked, args.backend, args.output_dir / f"row-{row}-{name}-model.npy")
            x = 16 + column * 240
            canvas.paste(Image.fromarray(cell), (x, y + 24))
            caption = name if args.profiles == "candidates" else ("Old" if name == "old" else "New: larger + black outline")
            draw.text((x, y + 248), caption, fill="black", font=font)
            scale = 224 / max(rgb.shape[:2])
            row_record["profiles"][name] = {
                "reference_radius_half_width_outline": list(profile),
                "native_pixels": dimensions,
                "ideal_224_pixels": {
                    "grasp_color_diameter": (2 * dimensions["radius_px"] + 1) * scale,
                    "release_color_span": (2 * dimensions["cross_half_length_px"] + 1) * scale,
                    "release_color_width": dimensions["cross_width_px"] * scale,
                    "outline": dimensions["outline_px"] * scale,
                },
            }
        measurements["rows"].append(row_record)
    measurements["model_preprocessing_receipts"] = PREPROCESS_RECEIPTS
    canvas.save(args.output_dir / f"marker-224-{args.backend}.png")
    (args.output_dir / f"marker-224-{args.backend}.json").write_text(
        json.dumps(measurements, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"image": str(args.output_dir / f"marker-224-{args.backend}.png"), "backend": args.backend}))


if __name__ == "__main__":
    main()
