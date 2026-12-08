"""Read a single RoboTwin native JPEG, including the unmarked clean-50 format."""
from io import BytesIO

import numpy as np
from PIL import Image


def native_rgb(buffer):
    with Image.open(BytesIO(bytes(buffer))) as image:
        if image.format != "JPEG":
            raise ValueError("Expected one native RoboTwin JPEG frame")
        standard_rgb = ("COM", b"XPL-RGB1") in image.applist
        rgb = np.array(image.convert("RGB"))
    return rgb if standard_rgb else np.ascontiguousarray(rgb[..., ::-1])
