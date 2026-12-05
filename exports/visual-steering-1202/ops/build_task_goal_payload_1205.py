"""Small code-only deployment bundle for this annotation correction."""
import io,json,tarfile
from pathlib import Path
B=Path(__file__).resolve().parents[1]
paths=['data/robotwin50_guidance.py','data/robotwin50_pipeline.py','data/point_semantics.py','data/robotwin50_language.py','data/review_versions.py','data/review_frames.py',
 'data/review_destination_points.py','data/test_stage_point_lifetime.py','data/test_stage_point_geometry.py','data/task_goal_geometry.py','data/test_task_goal_geometry.py','data/shake_targets.py','data/test_shake_targets.py','data/refine_receiver_stage.py','data/test_refine_receiver_stage.py',
 'inference/visual_guidance.py','inference/agent_tools.py','inference/test_agent_tools.py','inference/natural_collection_prompt.txt',
 'ops/deploy_task_goal_1205.py','ops/start_target_review_1205.py','ops/start_target_queue_1205.py',
 'ops/finish_target_errors_1205.py','ops/export_multi_episode_review_1204.py','ops/audit_goal_structure_1205.py',
 'ops/current_delivery_1205.py','ops/package_local_review_1205.py','ops/before_sft_data.py']
out=B/'private/task-goal-update-1205.tar.gz'
with tarfile.open(out,'w:gz') as tar:
 for name in paths:
  data=(B/name).read_bytes().replace(b'\r\n',b'\n');item=tarfile.TarInfo(name);item.size=len(data);tar.addfile(item,io.BytesIO(data))
print(json.dumps(dict(path=str(out),bytes=out.stat().st_size,files=len(paths))))
