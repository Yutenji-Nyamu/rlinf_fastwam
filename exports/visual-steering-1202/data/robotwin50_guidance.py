"""Stage-scoped event sources and the shared visual renderer."""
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


def stage_grasp_frames(events, arm, *, native_start, native_end):
    """Verified grasps inside this stage, excluding historical/raw close events.

    Preparatory closing (e.g. lift_pot's half-close before handle engagement)
    does not establish a grasp; that acquisition uses an explicit contact point.
    """
    return sorted({int(event['native_frame']) for event in events
                   if event['arm'] == arm and event['kind'] == 'grasp' and
                   native_start <= int(event['native_frame']) <= native_end})


def explicit_source_visible(current_segment, arm, native_frame, *,
                            native_start, native_end):
    """Consume a grasp source once; releasing does not revive the same marker.

    A later grasp explicitly inside this stage becomes eligible after release.
    A stage with no grasp keeps its explicit contact source: an earlier stage's
    gripper state must not suppress a newly instructed button/contact point.
    Stage-level source intent remains controlled by point_visibility.
    """
    if arm not in current_segment['arms'] or not native_start <= native_frame <= native_end:
        return False
    if not current_segment.get('point_visibility', {}).get(arm, {}).get('source', True):
        return False
    grasps = stage_grasp_frames(current_segment.get('verified_events', []), arm,
                                native_start=native_start, native_end=native_end)
    if not grasps:
        return True
    if native_frame > grasps[-1]:
        return False
    history = sorted({(int(event['native_frame']), event['kind'])
                      for event in current_segment.get('verified_events', [])
                      if event['arm'] == arm and event['kind'] in ('grasp','release') and
                      native_start <= int(event['native_frame']) < native_frame})
    return not history or history[-1][1] != 'grasp'


def explicit_target_visible(current_segment, arm, native_frame, *, native_start, native_end):
    """A placement goal expires after its verified release, not at prose end."""
    events=current_segment.get('verified_events', [])
    releases=[int(e['native_frame']) for e in events if e['arm']==arm and e['kind']=='release'
              and native_start<=int(e['native_frame'])<native_frame]
    if not releases:return True
    return any(e['arm']==arm and e['kind']=='grasp' and max(releases)<int(e['native_frame'])<=native_end
               for e in events)


def select_point_events(segments, current_segment, native_frame, *, strict=False,
                        native_start=None, native_end=None):
    """Select event-derived source points for the current instruction.

    Strict mode draws only a still-pending grasp explicitly belonging to this
    stage. It includes the grasp action's endpoint, then removes the source.
    Target crosses come from explicit semantic goals, never a release-TCP
    fallback. Native bounds must be supplied because stage indices can be in
    a different, subsampled canonical frame space.

    The default retains the historical G.2 pair behavior for callers outside
    the current RoboTwin50 pipeline; that pipeline explicitly enables strict.
    """
    if strict:
        if native_start is None or native_end is None:
            raise ValueError('Strict event sources require native stage bounds')
        if not native_start <= native_frame <= native_end:
            return []
        active = set(current_segment['arms'])
        visibility = current_segment.get('point_visibility', {})
        candidates = {(event['arm'], int(event['native_frame']))
                      for event in current_segment.get('verified_events', [])
                      if event['kind'] == 'grasp' and event['arm'] in active and
                      native_start <= int(event['native_frame']) <= native_end and
                      native_frame <= int(event['native_frame'])}
        selected = []
        for arm in sorted(active):
            if not visibility.get(arm, {}).get('source', True):
                continue
            if not explicit_source_visible(current_segment, arm, native_frame,
                    native_start=native_start, native_end=native_end):
                continue
            pending = sorted(at for a, at in candidates if a == arm)
            if pending:
                selected.append(dict(arm=arm, kind='grasp', native_frame=pending[0]))
        return selected
    return _legacy_point_events(segments, current_segment, native_frame)


def _legacy_point_events(segments, current_segment, native_frame):
    """Historical next grasp+release pair retained through release.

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
