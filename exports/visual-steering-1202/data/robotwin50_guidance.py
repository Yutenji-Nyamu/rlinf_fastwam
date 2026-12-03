"""Route dataset rendering through the exact inference dispatcher."""
from __future__ import annotations


def render_guidance(rgb, guidance, point_renderer):
    return point_renderer.render_guidance(rgb, guidance)
