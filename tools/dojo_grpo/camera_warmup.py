"""Generated from the installed RoboDojo EvalEnv.setup_scene by camera_config.py."""
from utils.cluttered_generator import UnStableError

def setup_scene(self, camera_stride):
    self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
    self._align_layout_success()
    success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(self)
    unstable_envs = [idx for idx in set(unstable_envs) if idx < self.num_envs]
    self.unstable_nums += len(unstable_envs)
    self.episode_nums -= len(unstable_envs)
    if not success or self.episode_nums <= 0:
        raise UnStableError("All scene Unstable Error!")
    for _ in range(10):
        self.render()
    for idx in range(200):
        self.sim_step()
        if idx % camera_stride == 0:
            self.obs_manager.render_for_capture()
            self.obs_manager.get_obs()
    if self.physx_monitor_enabled:
        self._check_physx_broken_envs()
