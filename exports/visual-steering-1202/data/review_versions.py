"""Small shared contract for cached reviews and the full-dataset completion flag."""
VERSION = 'task_goal_v4'
RENDER_REVIEW = 'raw_and_stage_start_overlays_v1'


def expected_render_review(config):
    value = RENDER_REVIEW
    if config['name'] == 'place_bread_skillet' and config.get('native_format') != 'recorded_npz':
        value += '_receiver_v2'
    if config['name'] in ('handover_mic', 'handover_block', 'put_bottles_dustbin'):
        value += '_handover_contact_v3'
    return value


def review_is_current(record, label, config):
    return (record.get('status') == 'reviewed' and record.get('version') == VERSION
            and record.get('render_review') == expected_render_review(config)
            and label.get('visual_review_version') == VERSION
            and not label.get('target_review_pending'))
