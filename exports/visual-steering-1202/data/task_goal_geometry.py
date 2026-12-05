"""Fixed RoboTwin task geometry for offline labels, not an online observation.

011_dustbin is static in dump_bin_bigbin and put_bottles_dustbin. The inspected mesh has an
open bag-lined mouth, no lid/handle above it. Use its stable horizontal ring
center and highest rim height, not its origin or the pouring gripper pose.
No simulator, planner, image model or mesh parser is needed at label time.
"""
import math


DUSTBIN_OPENING_POINT_ID = 'dustbin/opening_center'
DUSTBIN_SOURCE_HASHES = {
    'assets/objects/011_dustbin/visual/base0.glb':
        '36a94f463a16c33a9f5cc2c232e129e0ea9385ee728ff6baddfd3a1aa79b0263',
    'assets/objects/011_dustbin/model_data0.json':
        '32cde12d868cfb1824e50b1ab44c94b681097891f4c21cb110d91ace93c7345f',
    'envs/dump_bin_bigbin.py':
        '3bd57fe9172d59731db1ccf1bc9605dfe3ef08a0f7224edc720ea4812c214611',
    'envs/put_bottles_dustbin.py':
        '1c03a4b227daa7d285fa366944f1f75773e32dc6a7b73ab693217a13fcd42795',
    'envs/utils/create_actor.py':
        '5915c256a5c89982508465186f7e3d6487e807a930a51c242c98a897eef00c28',
}

# Opposite wall bounds of the complete upper wall rings, before asset scale.
# At 90% and 95% of mesh height the center agrees to <1e-8 local units.
DUSTBIN_RING_XZ_BOUNDS = (
    ((-1.3608243868113685, -0.8538182847650685),
     (1.3807799079013754, 0.8446141671838202)),
    ((-1.3628585665749624, -0.8540956690159583),
     (1.382814089342429, 0.8448915514347101)),
)
DUSTBIN_RIM_LOCAL_Y = 3.6581231742835882
DUSTBIN_SCALE = (0.2, 0.2, 0.2)
DUSTBIN_POSE_WXYZ = (-0.45, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5)
DUSTBIN_TASKS = ('dump_bin_bigbin', 'put_bottles_dustbin')


def dustbin_opening_world(*, table_z_bias=0.0):
    """Return the semantic mouth center in world coordinates.

    create_actor(self, ...) adds table_z_bias to the fixed actor pose.
    demo_clean sets random_table_height=0 and this task adds no height bias.
    The task quaternion [.5,.5,.5,.5] maps local (x,y,z) to (z,x,y).
    """
    bias = float(table_z_bias)
    if not math.isfinite(bias):
        raise ValueError('table_z_bias must be finite')
    cx = sum((lo[0]+hi[0])/2 for lo,hi in DUSTBIN_RING_XZ_BOUNDS)/2
    cz = sum((lo[1]+hi[1])/2 for lo,hi in DUSTBIN_RING_XZ_BOUNDS)/2
    sx,sy,sz = DUSTBIN_SCALE
    return [-0.45+cz*sz, cx*sx, DUSTBIN_RIM_LOCAL_Y*sy+bias]


def fixed_task_goal_candidates(task_name, *, table_z_bias=0.0):
    """Merge this point_id -> xyz map into each available frame's candidates.

    Both tasks use the same static asset, scale and declared pose. Dump passes
    self to create_actor, so preprocess adds table_z_bias. Put-bottles passes
    self.scene, so preprocess returns the declared pose without any table bias.
    The source files and demo_clean config were checked, not inferred by name.
    Preserve source hashes in the review receipt, rather than every prompt.
    """
    if task_name not in DUSTBIN_TASKS:
        return {}
    actor_z_bias = table_z_bias if task_name == 'dump_bin_bigbin' else 0.0
    return {DUSTBIN_OPENING_POINT_ID: dustbin_opening_world(table_z_bias=actor_z_bias)}


def fixed_task_goal_provenance(task_name):
    if task_name not in DUSTBIN_TASKS:
        return {}
    return {
        'point_id': DUSTBIN_OPENING_POINT_ID,
        'coordinate_source': 'fixed_task_asset_opening_geometry',
        'description': 'Center of the stationary receiving dustbin opening; not the pouring or release gripper position.',
        'method': 'mean center of stable upper wall rings in local x/z; visual mesh highest mouth rim in local y; asset scale then task pose',
        'source_sha256': {path: value for path,value in DUSTBIN_SOURCE_HASHES.items()
                          if not path.startswith('envs/') or path in
                          ('envs/utils/create_actor.py', f'envs/{task_name}.py')},
        'actor_pose_wxyz': list(DUSTBIN_POSE_WXYZ),
        'actor_height_bias': 'task_table_z_bias' if task_name == 'dump_bin_bigbin' else 'none_direct_scene',
        'verified_config': {'task_config': 'demo_clean', 'random_table_height': 0, 'table_height_bias': 0},
    }
