"""GR00T2 grasp/release points, shared by ordinary and recovery data."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def shared_renderer():
    from build_visual_pair import load_renderer
    return load_renderer(Path(__file__).resolve().parents[1]/'inference/visual_guidance.py')

def guidance_language_hint(guidance):
    return shared_renderer().guidance_language_hint(guidance)


def render_guidance(rgb, guidance, point_renderer):
    return point_renderer.render_guidance(rgb, guidance)


def select_point_events(segments, current_segment, native_frame):
    """Next grasp+release before grasp; retain that pair through release.

    Only semantically verified grasp/release events are eligible. An empty
    current segment stays unmarked (e.g. a contact-only or post-release step).
    Cross-segment lookup keeps the following release visible while approaching
    the grasp, even when language annotations split grasp and placement.
    """
    active = set(current_segment['arms']) & {
        event['arm'] for event in current_segment.get('verified_events', [])}
    all_events = {(event['arm'], event['kind'], int(event['native_frame']))
                  for segment in segments for event in segment.get('verified_events', [])}
    selected = []
    for arm in sorted(active):
        events = sorted((at, kind) for a, kind, at in all_events if a == arm)
        for at, kind in events:
            if kind != 'grasp':
                continue
            release = next((t for t, k in events if k == 'release' and t > at), None)
            if release is not None and native_frame > release:
                continue
            selected.append(dict(arm=arm, kind='grasp', native_frame=at))
            if release is not None:
                selected.append(dict(arm=arm, kind='release', native_frame=release))
            break
        else:
            # An explicitly annotated already-held segment can start with a
            # release only. Do not synthesize a missing grasp or a final release.
            release = next((t for t, k in events if k == 'release' and t >= native_frame), None)
            if release is not None:
                selected.append(dict(arm=arm, kind='release', native_frame=release))
    return selected
