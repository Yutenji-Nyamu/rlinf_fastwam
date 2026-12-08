"""Scoped camera profile for the three views actually used by policy and data.

RoboTwin's configured front camera is unused here. Keep scene construction and
physics unchanged; remove only its per-action render/readback. Native defaults
remain available by leaving RPENT_CAPTURE_CAMERAS unset.
"""
import os


def configure_collection_cameras(cameras):
    if os.environ.get('RPENT_CAPTURE_CAMERAS') != 'policy3':
        return None
    pairs=list(zip(cameras.static_camera_list,cameras.static_camera_name))
    head=[(c,n) for c,n in pairs if n=='head_camera']
    if len(head)!=1 or not cameras.collect_wrist_camera:
        raise ValueError('Collection requires exactly one head and both wrist cameras')
    cameras.static_camera_list=[head[0][0]]
    cameras.static_camera_name=['head_camera']
    # get_pcd is disabled, but keep the native head index internally consistent.
    cameras.head_camera_id=0
    spp=int(os.environ.get('RPENT_RAY_SPP','32'))
    if spp not in (4,8,32):
        raise ValueError('Use a measured render profile: 4, 8 or native 32 SPP')
    for camera in (head[0][0],cameras.left_camera,cameras.right_camera):
        camera.set_property('spp',spp)
    return dict(cameras=['head_camera','left_camera','right_camera'],spp=spp,
                skipped=[n for _,n in pairs if n!='head_camera'])
