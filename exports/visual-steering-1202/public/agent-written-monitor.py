def monitor(ctx):
    def qpos(entry):
        if not isinstance(entry, dict):
            return None
        raw = entry.get('qpos_target14')
        if raw is not None:
            if isinstance(raw, str):
                values = np.fromstring(raw.strip().strip('[]').replace(',', ' '), sep=' ')
            else:
                values = np.asarray(raw).reshape(-1)
            if values.size >= 14:
                return values
        for key in ('robot_state', 'after_robot_state', 'state'):
            if key in entry:
                values = qpos(entry[key])
                if values is not None:
                    return values
        return None
    previous = qpos(ctx.get('before_robot_state', {}))
    for entry in list(ctx.get('per_step', [])) + [ctx.get('robot_state', {})]:
        current = qpos(entry)
        if current is None:
            continue
        if previous is not None:
            for arm, index in (('left', 6), ('right', 13)):
                if previous[index] <= 0.5 and current[index] > 0.5:
                    return {'trigger': True, 'reason': 'gripper_open_transition', 'arm': arm}
        previous = current
    return False
