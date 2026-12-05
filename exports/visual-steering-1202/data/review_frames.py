"""Show pending acquisitions as well as the destination phase in one contact sheet."""
def semantic_review_frames(segments, frame_count, native_indices=None):
    frames={0,frame_count-1}
    for s in segments:
        start,end=s['start_frame'],s['end_frame']
        frames.add((start+end)//2)
        # A whole pick/place cycle can share one language segment. Its midpoint
        # may be after the source has correctly expired: show its start too.
        pending_grasp=any(e['kind']=='grasp' and (native_indices is None or
            int(native_indices[start])<=int(e['native_frame'])<=int(native_indices[end]))
            for e in s.get('verified_events',[]))
        if pending_grasp or any(
            p.get('semantic_role','source')=='source' for p in s.get('operation_points',[])):
            frames.add(start)
        for p in s.get('spatial_targets',[]):
            if 'start_frame' in p and 'end_frame' in p:
                frames.add((p['start_frame']+p['end_frame'])//2)
    return sorted(frames)
