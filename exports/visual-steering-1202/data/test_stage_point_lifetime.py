"""Instruction-point lifetime regressions, independent of rendering geometry."""
import pytest
from robotwin50_guidance import select_point_events, explicit_source_visible, stage_grasp_frames, explicit_target_visible


def event(arm, kind, at):
    return dict(arm=arm, kind=kind, native_frame=at)


def test_release_clears_destination_before_coarse_place_text_ends():
    s=stage([event('left','grasp',3),event('left','release',25)])
    assert explicit_target_visible(s,'left',25,native_start=20,native_end=40)
    assert not explicit_target_visible(s,'left',26,native_start=20,native_end=40)
    assert explicit_target_visible(s,'right',26,native_start=20,native_end=40)


def stage(events, arms=('left',), **extra):
    return dict(arms=list(arms), verified_events=events, **extra)


def select(current, frame, bounds, others=()):
    return select_point_events([current, *others], current, frame, strict=True,
                               native_start=bounds[0], native_end=bounds[1])


def test_other_stage_and_out_of_stage_future_grasp_do_not_leak():
    current = stage([event('left', 'grasp', 10), event('left', 'grasp', 50)])
    future = stage([event('left', 'grasp', 50), event('left', 'release', 80)])
    assert select(current, 11, (0, 20), [future]) == []
    assert select(stage([]), 0, (0, 20), [future]) == []


def test_source_ends_after_grasp_even_if_transport_still_shares_the_segment():
    grasp = event('left', 'grasp', 10)
    current = stage([grasp, event('left', 'release', 30)])
    assert select(current, 0, (0, 30)) == [grasp]
    assert select(current, 10, (0, 30)) == [grasp]
    assert select(current, 11, (0, 30)) == []
    assert select(current, 30, (0, 30)) == []


def test_release_never_synthesizes_a_target_or_revives_an_old_source():
    old = stage([event('left', 'grasp', 4)])
    current = stage([event('left', 'grasp', 4), event('left', 'release', 25)])
    assert select(current, 20, (20, 30), [old]) == []
    assert select(current, 26, (20, 30), [old]) == []


def test_explicit_visibility_can_hide_a_source_but_not_revive_history():
    current = stage([event('left', 'grasp', 10)],
                    point_visibility={'left': {'source': False}})
    assert select(current, 0, (0, 20)) == []
    current['point_visibility']['left']['source'] = True
    assert select(current, 11, (0, 20)) == []


def test_handover_keeps_only_the_receiving_hands_upcoming_grasp():
    receiver = event('right', 'grasp', 25)
    current = stage([event('left', 'grasp', 3), receiver,
                     event('left', 'release', 28)], arms=('left', 'right'))
    assert select(current, 20, (20, 30)) == [receiver]
    assert select(current, 26, (20, 30)) == []


def test_native_bounds_are_not_confused_with_subsampled_canonical_frames():
    grasp = event('left', 'grasp', 120)
    current = stage([grasp], start_frame=4, end_frame=12)
    assert select(current, 110, (108, 124)) == [grasp]
    assert select(current, 125, (108, 124)) == []
    with pytest.raises(ValueError, match='native stage bounds'):
        select_point_events([current], current, 110, strict=True)


def test_historical_pair_interface_is_preserved_until_explicitly_migrated():
    grasp, release = event('left', 'grasp', 10), event('left', 'release', 30)
    current = stage([grasp, release])
    assert select_point_events([current], current, 20) == [grasp, release]


def test_explicit_source_stays_consumed_after_release_in_the_same_stage():
    current = stage([event('left', 'grasp', 10), event('left', 'release', 20)])
    visible = lambda frame: explicit_source_visible(current, 'left', frame,
                                                     native_start=0, native_end=30)
    assert visible(0) and visible(10)
    assert not any(visible(frame) for frame in (11, 19, 20, 21, 30))


def test_explicit_source_allows_a_real_regrasp_then_is_consumed_again():
    current = stage([event('left', 'grasp', 10), event('left', 'release', 20),
                     event('left', 'grasp', 25), event('left', 'release', 28)])
    visible = lambda frame: explicit_source_visible(current, 'left', frame,
                                                     native_start=0, native_end=30)
    assert not visible(11) and not visible(20)
    assert visible(21) and visible(25)
    assert not visible(26) and not visible(29)
    assert select(current, 11, (0, 30)) == []
    assert select(current, 21, (0, 30)) == [event('left', 'grasp', 25)]


def test_contact_source_without_a_current_grasp_survives_old_gripper_history():
    contact = stage([event('left', 'grasp', 5), event('left', 'release', 15)])
    assert explicit_source_visible(contact, 'left', 25, native_start=20, native_end=30)
    contact['point_visibility'] = {'left': {'source': False}}
    assert not explicit_source_visible(contact, 'left', 25, native_start=20, native_end=30)


def test_explicit_handover_source_has_independent_arm_lifetimes():
    current = stage([event('left', 'grasp', 10), event('right', 'grasp', 25),
                     event('left', 'release', 28)], arms=('left','right'))
    assert not explicit_source_visible(current, 'left', 29, native_start=0, native_end=30)
    assert explicit_source_visible(current, 'right', 24, native_start=0, native_end=30)
    assert not explicit_source_visible(current, 'right', 26, native_start=0, native_end=30)


def test_reviewer_grasp_lookup_excludes_previous_held_and_other_stage_events():
    events = [event('left', 'grasp', 5), event('left', 'release', 22),
              event('right', 'grasp', 25), event('left', 'grasp', 40)]
    assert stage_grasp_frames(events, 'left', native_start=20, native_end=30) == []
    assert stage_grasp_frames(events, 'right', native_start=20, native_end=30) == [25]


def test_source_scope_is_in_native_frames_and_rejects_inactive_arms():
    current = stage([event('left', 'grasp', 120)], start_frame=4, end_frame=12)
    assert explicit_source_visible(current, 'left', 110, native_start=108, native_end=124)
    assert not explicit_source_visible(current, 'left', 121, native_start=108, native_end=124)
    assert not explicit_source_visible(current, 'left', 125, native_start=108, native_end=124)
    assert not explicit_source_visible(current, 'right', 110, native_start=108, native_end=124)


def test_pot_preparatory_close_is_not_a_recorded_grasp_at_contact_boundary():
    # lift_pot closes to a half-position before approaching both handles.
    # The approach end (101 in ep0) is not itself a verified grasp event.
    raw_events = [event('left', 'close', 15), event('right', 'close', 15)]
    for arm in ('left','right'):
        assert stage_grasp_frames(raw_events, arm, native_start=0, native_end=101) == []
    contact = stage([], arms=('left','right'))
    assert select(contact, 101, (0,101)) == []
    assert all(explicit_source_visible(contact, arm, 101, native_start=0, native_end=101)
               for arm in ('left','right'))


def test_pot_contact_sources_end_at_semantic_acquisition_without_grasp_event():
    contact = stage([], arms=('left','right'),
                    point_visibility={arm: {'source': True} for arm in ('left','right')})
    lift = stage([], arms=('left','right'),
                 point_visibility={arm: {'source': False} for arm in ('left','right')})
    for arm in ('left','right'):
        assert explicit_source_visible(contact, arm, 96, native_start=0, native_end=96)
        assert not explicit_source_visible(contact, arm, 97, native_start=0, native_end=96)
        assert not explicit_source_visible(lift, arm, 97, native_start=97, native_end=105)
