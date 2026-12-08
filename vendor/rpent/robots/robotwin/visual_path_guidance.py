"""RGB-only path/optional-event interface for all 50 task families.

Time-colored paths follow GR00T2 G.2 p107; both-arm support is this RoboTwin
adaptation. Palette and path sample count are explicit rendering choices.
"""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw


def render_path_guidance(rgb: np.ndarray, guidance: dict, *, point_renderer=None) -> np.ndarray:
    guidance = normalize_path_guidance(guidance, rgb.shape)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    scale = min(image.width / 640, image.height / 480)
    width, outline = max(1, int(7 * scale + 0.5)), max(1, int(5 * scale + 0.5))
    for path in guidance["paths"]:
        points = path["uv"]
        for index in range(1, len(points)):
            if points[index - 1] is None or points[index] is None:
                continue
            progress = index / max(1, len(points) - 1)
            # Opaque blue->cyan (right), violet->magenta (left), time increasing.
            color = (255, 0, round(128 + 127 * progress)) if path["arm"] == "left" else (0, round(80 + 175 * progress), 255)
            xy = [tuple(points[index - 1]), tuple(points[index])]
            draw.line(xy, fill=(0, 0, 0), width=width + 2 * outline)
            draw.line(xy, fill=color, width=width)
    result = np.asarray(image).copy()
    if point_renderer:
        for event in guidance.get("event_points", []):
            result = point_renderer(result, {"arm": event["arm"], event["kind"]: event["uv"]})
    image = Image.fromarray(result)
    draw = ImageDraw.Draw(image)
    for primitive in guidance.get("primitives", []):
        color = (255, 0, 255) if primitive["arm"] == "left" else (0, 255, 255)
        if primitive["kind"] == "box":
            draw.rectangle(primitive["xyxy"], outline=color, width=width)
        elif primitive["kind"] == "arrow":
            points = [tuple(point) for point in primitive["points"]]
            draw.line(points, fill=color, width=width)
            if len(points) >= 2:
                end, previous = np.asarray(points[-1]), np.asarray(points[-2])
                direction = end - previous
                norm = float(np.linalg.norm(direction))
                if norm:
                    direction /= norm
                    normal = np.array([-direction[1], direction[0]])
                    base = end - direction * 16 * scale
                    draw.polygon([tuple(end), tuple(base + normal * 7 * scale), tuple(base - normal * 7 * scale)], fill=color)
        else:
            raise ValueError(f"Unknown annotated primitive: {primitive['kind']}")
    return np.asarray(image).copy()


def normalize_path_guidance(guidance: dict, image_shape) -> dict:
    import copy
    if not isinstance(guidance, dict) or guidance.get("schema") != "robotwin50-guidance-v1":
        raise ValueError("Expected robotwin50-guidance-v1 schema")
    height, width = image_shape[:2]
    result = copy.deepcopy(guidance)

    def arm(value):
        if value not in ("left", "right"):
            raise ValueError("Path/primitive arm must be left or right")

    def point(value, nullable=False):
        if value is None and nullable:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 2 or any(isinstance(x, bool) for x in value):
            raise ValueError("Expected numeric [u,v] pixel coordinate")
        uv = np.asarray(value, dtype=np.float64)
        if not np.isfinite(uv).all() or not (0 <= uv[0] < width and 0 <= uv[1] < height):
            raise ValueError(f"Coordinate outside original {width}x{height} image: {value}")
        return uv.tolist()

    for key in ("paths", "event_points", "primitives"):
        result.setdefault(key, [])
        if not isinstance(result[key], list):
            raise ValueError(f"guidance.{key} must be a list")
    if not any(result[key] for key in ("paths", "event_points", "primitives")):
        raise ValueError("Path guidance needs paths, event points or annotated primitives")
    for path in result["paths"]:
        arm(path.get("arm"))
        if not isinstance(path.get("uv"), list) or not path["uv"]:
            raise ValueError("Path needs temporally ordered pixel coordinates")
        path["uv"] = [point(uv, nullable=True) for uv in path["uv"]]
    for event in result["event_points"]:
        arm(event.get("arm"))
        if event.get("kind") not in ("grasp", "release"):
            raise ValueError("Event kind must be grasp or release")
        event["uv"] = point(event.get("uv"))
    for primitive in result["primitives"]:
        arm(primitive.get("arm"))
        if primitive.get("kind") == "box":
            box = primitive.get("xyxy")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError("Box needs [x0,y0,x1,y1]")
            first, last = point(box[:2]), point(box[2:])
            if first[0] > last[0] or first[1] > last[1]:
                raise ValueError("Box corners must be ordered")
            primitive["xyxy"] = first + last
        elif primitive.get("kind") == "arrow":
            points = primitive.get("points")
            if not isinstance(points, list) or len(points) < 2:
                raise ValueError("Arrow needs at least two ordered points")
            primitive["points"] = [point(uv) for uv in points]
        else:
            raise ValueError("Primitive kind must be box or arrow")
    return result
