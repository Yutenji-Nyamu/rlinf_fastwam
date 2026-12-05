"""Check a partially clipped receiver or a held object with the native RGB calibration.

The evidence file identifies original expert episodes. Its pixel measurements are in
the raw 320 x 240 camera frame. A cap is evaluated only at the agent's six targets.
"""
import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def project(matrix, xyz):
    v = matrix @ np.r_[xyz, 1.]
    if v[2] <= 0:
        raise ValueError('Anchor lies behind the camera')
    return v[:2] / v[2]


def camera(h, name, frame):
    cam = h['observation'][name]
    return np.asarray(cam['intrinsic_cv'][frame]), np.asarray(cam['extrinsic_cv'][frame])


def held_transform(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def measure_cap(h, native, sample, response):
    poses = native['arms'][sample['arm']]['tcp']
    projections, points, rows = [], [], []
    for name, pose_frame, camera_frame, xy in sample['anchors']:
        k, e = camera(h, name, camera_frame)
        p = k @ e @ held_transform(poses[pose_frame])
        rows.extend([p[0] - xy[0]*p[2], p[1] - xy[1]*p[2]])
        projections.append(p)
        points.append(xy)
    rows = np.asarray(rows)
    offset, _, rank, _ = np.linalg.lstsq(rows[:, :3], -rows[:, 3], rcond=None)
    errors = [float(np.linalg.norm(project(p, offset) - xy)) for p, xy in zip(projections, points)]
    if rank != 3 or max(errors) > 6:
        raise ValueError(f'Bottle reference inconsistent across anchors: {errors}')
    goals = [m for s in response['segments'] for m in s['motion_targets']]
    if len(goals) != 6 or any(m['arm'] != sample['arm'] for m in goals):
        raise ValueError('Expected six motion targets of the observed arm')
    world, checks = {}, []
    for goal in goals:
        f = goal['frame']
        at = int(native['indices'][f])
        xyz = (held_transform(poses[at]) @ np.r_[offset, 1.])[:3]
        k, e = camera(h, 'head_camera', at)
        uv = project(k @ e, xyz)
        visible = bool(0 <= uv[0] < 320 and 0 <= uv[1] < 240)
        if visible != (goal['visibility'] == 'visible'):
            raise ValueError(f'Image and projected cap visibility disagree at frame {f}')
        if visible and np.linalg.norm(uv - np.asarray(goal['uv'])*[319.5, 239.5]) > 6:
            raise ValueError(f'Projected cap disagrees with the observed part at frame {f}')
        world[str(f)] = xyz.tolist()
        checks.append(dict(frame=f, native_uv=uv.tolist(), visible=visible))
    return dict(method='rigid_cap_at_six_demonstrated_goals', observations=sample['anchors'],
                local_cap_m=offset.tolist(), fit_error_native_pixels=errors, endpoints=checks, motion_world=world)


def measure_pad(h, sample):
    k, e = camera(h, 'head_camera', 0)
    bgr = cv2.imdecode(np.frombuffer(h['observation/head_camera/rgb'][0], np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    domain = np.zeros(image.shape, bool)
    domain[int(.65*image.shape[0]):, int(.78*image.shape[1]):] = True
    region = (image < 45) if sample['shade'] == 'black' else ((image > 90) & (image < 200))
    curves, _ = cv2.findContours((domain & region).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boundary = max(curves, key=cv2.contourArea)
    outline = boundary[:, 0, :]
    corner = outline[np.argmin(outline.sum(axis=1))]
    if not np.array_equal(corner, sample['corner']):raise ValueError('Wrong pad or camera crop')
    rotation, shift = e[:, :3], e[:, 3]
    origin = -rotation.T @ shift
    ray = rotation.T @ np.linalg.solve(k, np.r_[corner, 1.])
    # RoboTwin's object has half-extents (0.035,0.065,0.0005), unrotated at z=0.741.
    centre = origin + ray*(.7415-origin[2])/ray[2] + np.array([.035, -.065, 0.])
    polygon = [project(k@e, centre + [x,y,0.]) for x,y in
               [(-.035,.065), (.035,.065), (.035,-.065), (-.035,-.065)]]
    predicted, observed = np.zeros_like(image), np.zeros_like(image)
    cv2.fillConvexPoly(predicted, np.rint(polygon).astype(np.int32), 1)
    cv2.drawContours(observed, [boundary], 0, 1, -1)
    pred, obs = predicted.astype(bool) & domain, observed.astype(bool)
    iou = np.count_nonzero(pred & obs) / np.count_nonzero(pred | obs)
    if iou < .95:raise ValueError(f'Pad outline disagrees with actual image: {iou:.3f}')
    return dict(method='receiver_corner_on_calibrated_horizontal_plane', pad_center_world=centre.tolist(),
                native_uv=project(k@e,centre).tolist(), corner=corner.tolist(), contour_iou=float(iou))


def apply_receiver_measurement(response, measurement, candidates):
    stages = [s for s in response['segments'] if s['unresolved']]
    if len(stages) != 2 or any(len(s['arms']) != 1 or 'mat' not in s['note'].lower() and
                               'surface' not in s['note'].lower() for s in stages):
        raise ValueError('The outstanding question must be the placement surface')
    candidates[0]['pad_surface_center'] = measurement['pad_center_world']
    for stage in stages:
        arm = stage['arms'][0]
        if arm['target_mode'] != 'none' or arm['arm'] != 'right':
            raise ValueError('Unexpected original receiver annotation')
        arm.update(target_mode='sim_point',target_frame=0,target_point_id='pad_surface_center',
                   target_description='Center of the receiving mouse pad.')
        stage.update(unresolved=False,note='Receiver center confirmed by calibrated pad outline in the unoccluded initial image.')


def main():
    from build_visual_pair import prepare_source
    from review_destination_points import review
    from review_versions import VERSION, review_is_current
    from robotwin50_pipeline import episode_data
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, default=Path(__file__).with_name('expert_anchor_evidence.json'))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    sources = {c['name']:c for c in json.loads((args.root/'source_manifest.json').read_bytes())['sources']}
    output = []
    for sample in json.loads(args.evidence.read_bytes()):
        task, ep = sample['task'], sample['episode']
        config = sources[task]
        if config.get('native_format') == 'recorded_npz' or config['provenance']['revision'] != '9dc9299c163db059931898a9f0852098a61155a1':
            raise ValueError('Measurements belong to the pinned original expert episodes')
        prior = args.root/'target-review-1205'/task/f'episode_{ep:06d}.attempt-2.json'
        _, _, _, _, native, _ = episode_data(config, prepare_source(config), ep)
        with zipfile.ZipFile(config['native_archive']) as z:
            with h5py.File(io.BytesIO(z.read(config['native_file_template'].format(episode_index=ep)))) as h:
                if 'corner' in sample: measured = measure_pad(h, sample)
                else: measured = measure_cap(h, native, sample, json.loads(prior.read_bytes())['response'])
        row = dict(task=task, episode=ep, measured=measured)
        if args.apply:
            result = review(config, ep, args.root, measurement=measured)
            row['status'] = result['status']
            if result['status'] != 'reviewed':raise ValueError(f'{task}/{ep} needs further review')
        output.append(row)
    if args.apply:
        complete = 0
        for task, config in sources.items():
            for ep in range(50):
                filename = f'episode_{ep:06d}.json'
                label = json.loads((args.root/'annotations'/task/filename).read_bytes())
                result = json.loads((args.root/'target-review-1205'/task/filename).read_bytes())
                complete += review_is_current(result, label, config)
        if complete == 2500 and len(sources) == 50:
            import time
            receipt = dict(version=VERSION,episodes=complete,reviewed=complete,time=time.time())
            for filename in ['TASK_GOAL_V4_COMPLETE.json', 'TARGET_REVIEW_COMPLETE.json']:
                dest = args.root/filename
                temp = dest.with_suffix('.next')
                temp.write_text(json.dumps(receipt))
                os.replace(temp,dest)
    print(json.dumps(output))


if __name__ == '__main__':
    main()
