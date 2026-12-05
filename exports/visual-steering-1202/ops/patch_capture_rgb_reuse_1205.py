"""Reuse unchanged post-action RGB as next pre-action RGB inside one native chunk."""
import ast,hashlib,json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');p=B/'rpent/robots/robotwin/rlinf_env.py'
s=p.read_text();before=hashlib.sha256(s.encode()).hexdigest()
if 'RPENT_REUSE_CAPTURE_RGB' not in s:
 backup=B/'runtime-before-1205/rlinf_env_before_rgb_reuse.py';backup.write_text(s)
 a='        executed = 0\n        with sub_env.lock:'
 assert s.count(a)==1
 s=s.replace(a,'        reuse_capture_rgb = capture_dir and environ.get("RPENT_REUSE_CAPTURE_RGB", "0") == "1"\n        next_capture_observation = None\n'+a)
 a='                        self, sub_env, _camera_meta(self._get_camera(sub_env, "head"))\n'
 assert s.count(a)==1
 s=s.replace(a,'                        self, sub_env, _camera_meta(self._get_camera(sub_env, "head")),\n                        observation=next_capture_observation if reuse_capture_rgb else None,\n')
 a='                    head_rgb = sub_env.task.get_obs()["observation"]["head_camera"][\n                        "rgb"\n                    ]'
 assert s.count(a)==1
 s=s.replace(a,'                    post_observation = sub_env.task.get_obs()["observation"]\n                    if reuse_capture_rgb:\n                        next_capture_observation = post_observation\n                    head_rgb = post_observation["head_camera"]["rgb"]')
 ast.parse(s);p.write_text(s)
print(json.dumps(dict(time=time.time(),before=before,after=hashlib.sha256(p.read_bytes()).hexdigest(),default_enabled=False)))
