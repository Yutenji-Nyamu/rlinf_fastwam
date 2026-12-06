"""Small shared contract for cached reviews and the full-dataset completion flag."""
VERSION = 'task_goal_v4'
RENDER_REVIEW = 'raw_and_stage_start_overlays_v1'
CONTACT_TASKS = {'scan_object', 'beat_block_hammer', 'click_alarmclock', 'click_bell'}
CONTACT_SUFFIX = '_executed_contact_v1'
REPLANNED_SCAN_VERSION = 'native_commands_and_chunk_entries_v1'


def outdated_scan_alignment(record, config):
    evidence=record.get('recorded_contact') or {}
    return (config.get('native_format')=='recorded_npz' and config['name']=='scan_object'
            and evidence.get('mode')=='recorded_replans' and evidence.get('scan_plan_version')!=REPLANNED_SCAN_VERSION)


def unresolved_recorded_scan(record, config):
    return (config.get('native_format')=='recorded_npz' and config['name']=='scan_object'
            and (record.get('recorded_contact') or {}).get('status')=='visual_review')


def expected_render_review(config):
    value = RENDER_REVIEW
    if config['name'] == 'place_bread_skillet' and config.get('native_format') != 'recorded_npz':
        value += '_receiver_v2'
    if config['name'] in ('handover_mic', 'handover_block', 'put_bottles_dustbin'):
        value += '_handover_contact_v3'
    if config.get('native_format') == 'recorded_npz' and config['name'] in CONTACT_TASKS:
        value += CONTACT_SUFFIX
    return value


def review_is_current(record, label, config):
    return (record.get('status') == 'reviewed' and record.get('version') == VERSION
            and record.get('render_review') == expected_render_review(config)
            and label.get('visual_review_version') == VERSION
            and (not expected_render_review(config).endswith(CONTACT_SUFFIX)
                 or label.get('execution_contact_version') == CONTACT_SUFFIX)
            and not label.get('target_review_pending') and not outdated_scan_alignment(record,config)
            and not unresolved_recorded_scan(record,config))
