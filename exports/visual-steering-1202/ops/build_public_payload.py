"""Build a reviewed source-only payload; no private logs, caches or credentials."""
from pathlib import Path
import io,json,os,tarfile
root=Path(__file__).resolve().parents[3];base=root/'exports/visual-steering-1202';paths=[]
for folder in ['inference','training']:
 for p in (base/folder).iterdir():
  if p.is_file() and p.suffix in ['.py','.sh','.md','.txt','.json']:
   paths.append(p)
paths+=list((base/'training/config').glob('*.yaml'))
for n in ['build_visual_pair.py','inspect_schema.py','recover_sources.py','relabel_g2.py','run_prepare.sh','export_recovery_example.py','recovery_to_lerobot.py','README.md']:
 paths.append(base/'data'/n)
paths+=list((base/'data').glob('robotwin50_*.py'))+[base/'data/export_joint_samples.py']
paths += [base/'data'/n for n in ['annotation_frames.py','annotation_motion.py','annotation_review_frames.py','prepare_collected_successes.py','merge_joint_roots.py']]
paths.append(base/'data/point_semantics.py')
paths.append(base/'ops/compare_official_clean_sizes.py')
paths.append(base/'ops/label_ready_collected.py')
paths += [base/'ops'/n for n in ('inspect_recovery_iteration.py','recheck_mug_recovery.py','check_native_stamp_control.py','recheck_native_pot.py','read_upstream_stamp.py','inventory_official_recovery.py','audit_teacher_interfaces.py')]
paths += [base/'ops'/n for n in ('ranking_recovery_figure.py','profile_recovery_stages.py','probe_recovery_capacity.py','compare_replay_starts.py','audit_recovery_causes.py','validate_recovery_changes.py')]
paths.append(base/'data/test_plate_review_routing.py')
paths += [base/'data'/n for n in ('expert_release.py','read_expert_release.py','EXPERT_RELEASE.md')]
paths += [base/'data'/n for n in ('expert_anchor_review.py','expert_anchor_evidence.json')]
paths += [base/'data'/n for n in ('inspect_robotwin50_archives.py','inventory_robotwin50.py','make_robotwin50_coverage.py')]
paths += [base/'ops'/n for n in ('verify_expert_release.py','publish_expert_release.py')]
paths.append(base/'ops/verify_expert_anchor_frames.py')
paths.append(base/'ops/refresh_expert_delivery_1205.py')
paths += [base/'ops'/n for n in ('probe_annotation_effort.py','verify_annotation_reuse.py','check_collected_plate.py',
    'probe_point_review_effort.py','start_online_effort_trial.py','online_effort_results.py','usage_by_role.py')]
paths += [base/'ops'/n for n in ('collection_first_queue.py','test_collection_first_queue.py','audit_instruction_sources.py')]
paths += [base/'data'/n for n in ['review_destination_points.py','shake_targets.py','test_stage_point_geometry.py']]
paths += [base/'data'/n for n in ['recovery_execution.py','test_recovery_execution.py']]
paths += [p for p in (base/'gallery').iterdir() if p.is_file() and p.suffix in ('.md','.html','.js','.css')]
paths+=list((base/'data/annotations').rglob('*.json'))
for n in ['build_public_payload.py','activate_formal_queue.py','formal_before_expo.py','prepare_formal_hook.py','verify_formal_hook.py','pose_job.py','prepare_slot.py','prepare_scope.py','configure_slot.py','prepare_retry_slot.py','prepare_sft_command.py','prepare_online_1203.py','add_behavior_1203.py','arm_online_1203.py','single_sft_queue_1203.py']:
 paths.append(base/'ops'/n)
paths+=list((base/'ops/native-wait').glob('*.py'))+list((base/'ops/native-wait').glob('*.md'))
for n in ['prepare_slot6_1203.py','arm_slot6_1203.py','add_marker_follow_check_1203.py','prepare_recovery_retry_1203.py','route_formal50_1203.py','verify_grpo_return_1203.py','current_status_1203.py','collect_result_bundle_1203.py','export_recovery_dataset_1203.py','collect_recovery_reading_1203.py','render_reading_results_1203.py','render_recovery_reading_1203.py','resume_sources_1203.py','finish_source_transfer_1203.py','record_source_ready_1203.py','build_points_samples_1203.py','normalize_recovery_points_1203.py','update_points_prompts_1203.py']:
 paths.append(base/'ops'/n)
paths.append(base/'README.md')
paths.extend([base/'ops/server_delivery_1203.py',base/'ops/requeue_teacher_route.py'])
paths += [base/'ops'/n for n in ('audit_recovery_layers.py','inspect_teacher_contract.py','reconcile_teacher_contract.py')]
paths += [base/'ops'/n for n in ['before_sft_data.py','prepare_collection_queue_1203.py',
 'build_runtime_queue_payload.py','deploy_queue_source.py','check_collected_conversion.py','check_operation_joint.py',
 'render_operation_examples_1203.py','prepare_natural_pilot_1203.py','arm_natural_pilot_1203.py',
 'check_joint_merge.py','check_contact_adapters.py','label_natural_pilot.py','delivery_status_1204.py',
 'collect_precision_curves_1204.py']]
paths += [base/'ops'/n for n in ['export_label_gallery_1204.py','package_gallery_assets_1204.py',
 'inspect_progress_1204.py','retry_annotation_transport_1204.py','retry_annotation_semantics_1204.py',
 'deploy_annotation_retry_1204.py','plot_precision_current_1204.py','prepare_collection50_candidate.py','review_status_1204.py']]
for n in ['prepare_global_batch_slot_1203.py','arm_global_batch_slot_1203.py','batch_slot_status_1203.py','verify_batch_grpo_return_1203.py','collect_grpo_curves_1203.py','render_grpo_curves_1203.py','plot_grpo_1203.py','publish_grpo_curves_1203.py']:
 paths.append(base/'ops'/n)
docs=root/'docs/rpent_robotwin_pi05/visual_steering_20261202'
paths.append(docs/'evidence/reference_parallel_grpo_0906.md')
paths += [docs.parent/n for n in ('README.md','HANDOFF_VISUAL_STEERING_20261202.md','REUSE.md',
    'DESIGN.md','EXECUTION.md','PLAN.md','RESULTS.md','RUN.md','GPU_HANDOFF.md','ISSUES.md','OPERATIONS.md')]
paths.append(base/'ops/retry_sft_precision.py')
paths += [base/'ops'/n for n in ['launch_quality_review_1204.py','finish_missing_labels_1204.py',
 'finish_quality_review_1204.py','start_quality_finisher_1204.py','visual_priority_pipeline_1204.py',
 'check_collection_classification_1204.py','final_status_1204.py','start_natural_recovery_online_1204.py',
 'export_annotation_process_1204.py','record_review_adjudication_1204.py','annotation_audit_1204.py',
 'analyze_grpo_current_1204.py','build_inline_review_1204.py','plot_review_1204.py',
 'package_current_gallery_images_1204.py','publish_gallery_images_1204.py',
 'check_tool_budget_1204.py','adjudicate_dump_point_1204.py','finalize_delivery_doc_1204.py',
 'export_review_changes_1204.py','unpack_review_gallery_1204.py']]
paths.append(docs/'17_CURRENT_DELIVERY_20261204.md')
paths += [docs/'18_ANNOTATION_METHOD_AND_TOOL_POINTS.md',docs/'19_GRPO_TERMINAL_REWARD_REVIEW.md']
paths.append(docs/'20_LOCAL_GALLERY_AND_COLLECTION.md')
paths.append(docs/'archive/HANDOFF_before_local_semantics_20261204.md')
paths += [base/'ops'/n for n in [
 'migrate_two_point_semantics_1204.py','audit_point_roles_1204.py',
 'probe_render_cost_1204.py','launch_render_probe_1204.py',
 'prepare_capture_update_1204.py','deploy_capture_update_1204.py',
 'restart_collection_parallel_1204.py','build_semantics_payload_1204.py',
 'deploy_semantics_1204.py','launch_updated_gallery_1204.py','build_local_gallery_1204.py',
 'collection_parallel_v2_status_1204.py','pack_round_receipts_1204.py',
 'terminal_grpo_queue_1204.py','after_visual_sft_1204.py',
 'check_terminal_recipe_1204.py','check_evaluation_no_teacher_1204.py',
 'build_after_visual_payload_1204.py','deploy_after_visual_1204.py',
 'preselect_real_failure_1204.py','refresh_delivery_snapshot_1204.py']]
paths += [base/'ops'/n for n in [
 'export_multi_episode_review_1204.py','publish_multi_review_assets_1204.py','build_multi_review_1204.py',
 'patch_collection_timing_1204.py','restart_collection_measured_1204.py','inspect_collection_cost_1204.py',
 'inspect_corner_cases_1204.py','collection_throughput_receipt_1204.py','analyze_terminal_groups_1204.py',
 'correct_contact_semantics_1204.py','pause_quality_for_adjudication_1204.py','resume_contact_review_1204.py',
 'review_collection_progress_1204.py','inspect_review_sources_1204.py','contact_review_status_1204.py',
 'inspect_last_contact_examples_1204.py','inspect_cup_projection_1204.py','adjudicate_cup_projection_1204.py',
 'adjudicate_dump44_1204.py','review_native_diff_1204.py']]
paths += [docs/'00_INDEX.md',docs/'01_USER_IDEAS.md',docs/'04_BASELINE_AND_ENGINEERING_TREE.md']
paths += [p for p in docs.glob('*.md') if p.name[:2] in [str(n) for n in range(21,44)]]
paths += [base/'ops'/n for n in ('archive_completed_visual_runs.py','pause_data_creation.py',
    'verify_data_hold.py','freeze_inventory.py','package_recovery_snapshot.py','release_recovery_labels.py',
    'publish_recovery_snapshot.py','MODELSCOPE_RECOVERY_CARD.md','verify_recovery_release.py','publish_recovery_labels_release.py')]
paths.append(base/'data/read_recovery_release.py')
paths += [base/'ops'/n for n in ('profile_agent_calls.py','length_and_recovery_budget.py','weekly_cost_window.py',
    'prepare_public_dataset.py','modelscope_expert_release.py','verify_modelscope_expert_download.py','MODELSCOPE_DATASET_CARD.md')]
paths += [base/'ops'/n for n in ('calibrate_collected_clock.py','refresh_collected_contact.py','measure_collected_scans.py','verify_collected_contact.py')]
paths.append(base/'data/recorded_contact_review.py')
paths += [base/'ops'/n for n in ('random_collected_review.py','compare_point_review_models.py','export_random_collected_review.py','install_random_collected_review.py','review_collected_stacks_1206.py')]
paths.append(base/'data'/'reuse_collected_reviews.py')
paths += list((docs/'audit_1205').glob('*.md'))
paths += [base/'data'/n for n in ['task_goal_geometry.py','test_task_goal_geometry.py','test_stage_point_lifetime.py','test_shake_targets.py']]
paths += [base/'data'/n for n in ['refine_receiver_stage.py','test_refine_receiver_stage.py']]
paths += [base/'data'/n for n in ['review_versions.py','review_frames.py','test_handover_refinement.py']]
paths += [base/'ops'/n for n in ['progress_generalization_1205.py','export_generalization_audit_1205.py','check_generalization_1205.py','start_contact_generalization_1205.py','deploy_contact_review_1205.py','prepare_success_examples_1205.py']]
paths += [base/'ops'/n for n in ['start_evening_gallery_1205.py','evening_work_status_1205.py','export_success_examples_1205.py','inspect_success_labels_1205.py','review_success_boundary_1205.py']]
paths += [base/'ops/update_evening_docs_1205.py',base/'ops/review_success_handover_1205.py',docs/'archive/21_before_evening_1205.md']
paths += [base/'ops'/n for n in ['add_observed_frame_feedback_1205.py','inspect_receiver_stage_1205.py','check_receiver_refinement_1205.py']]
paths.append(base/'ops/switch_global_collection_1205.py')
paths += [base/'ops'/n for n in ['collection_drain_status_1205.py','export_bin30_contact_1205.py','retry_offscreen_roller_1205.py']]
paths.append(base/'ops/record_regular_budget_1205.py')
paths += [base/'ops'/n for n in ['record_scheduler_checks_1205.py','finalize_review_delivery_1205.py']]
paths += [docs/'archive'/n for n in ['04_before_task_goal_v4_1205.md','21_before_final_iteration_1205.md']]
paths += [base/'ops'/n for n in ['recovery_liveness_1205.py','export_shake_endpoint_frames_1205.py','inspect_v4_pending_1205.py','inspect_lift_pot_contact_1205.py','start_natural_v4_review_1205.py','review_roller_source_feedback_1205.py','reset_remaining_v4_1205.py','check_v4_joint_1205.py']]
paths += [base/'ops'/n for n in ['audit_goal_structure_1205.py','build_task_goal_payload_1205.py','deploy_task_goal_1205.py','pause_obsolete_review_1205.py','start_v4_gallery_1205.py','start_v4_gallery_review_1205.py','record_visual_feedback_1205.py','dustbin_mesh_geometry_1205.py','probe_dustbin_opening_1205.py','inspect_v4_pilot_1205.py']]
paths += [base/'ops'/n for n in [
 'current_delivery_1205.py','write_delivery_docs_1205.py','build_local_status_1205.py',
 'audit_shake_targets_1205.py','summarize_codex_usage_1205.py','fetch_related_dataset_metadata_1205.py',
 'recovery_model_probe_1205.py','probe_lazy_curobo_1205.py','start_lazy_probe_1205.py',
 'deploy_lazy_curobo_1205.py','resize_lazy_collection_1205.py','unpack_lazy_runtime_1205.py',
 'probe_expert_geometry_1205.py','project_expert_geometry_1205.py','use_static_api_targets_1205.py',
 'deploy_scene_points_1205.py','deploy_geometry_data_1205.py','start_target_queue_1205.py',
 'start_target_review_1205.py','retry_five_targets_1205.py','resume_target_full_1205.py',
 'patch_capture_rgb_reuse_1205.py','probe_capture_rgb_reuse_1205.py','start_capture_reuse_probe_1205.py','enable_capture_rgb_reuse_1205.py',
 'requeue_scene_capture_failures_1205.py','package_local_review_1205.py','prepare_natural_examples_1205.py',
 'export_natural_examples_1205.py','install_natural_examples_local_1205.py','refine_natural_execution_1205.py','finish_target_errors_1205.py','collect_delivery_receipts_1205.py','publish_final.py','publish_rpent.py']]
paths += list((docs/'archive').glob('*before_visual_priority_20261204.md'))
for n in ['02_EXISTING_STACK.md','03_LITERATURE_AND_CHOICES.md','04_BASELINE_AND_ENGINEERING_TREE.md','06_RECOVERY_SOURCES.md','07_RECOVERY_SANDBOX_PLAN.md','08_RECIPE_SOURCE_MATRIX.md','09_TRAINING_AND_MULTITASK.md','10_AGENT_TOOLS_AND_RECOVERY.md','11_INPUT_OUTPUT_EXAMPLES.md','12_ROBOTWIN50_DATA_AND_LABELS.md','13_OPERATION_AND_RECOVERY.md','14_REQUEST_AUDIT.md','15_REVIEW_DELIVERY_20261204.md','16_PARALLEL_COLLECTION.md','ROBOTWIN50_COVERAGE.json','RESEARCH_CAVEATS.md']:
 paths.append(docs/n)
paths+=list((docs/'evidence').glob('robotwin50_*.json'))
paths += [p for p in (base/'public').rglob('*') if p.is_file() and p.name!='failed-online-commands-1206.json']
out=Path(os.environ.get('VISUAL_SOURCE_PAYLOAD',str(base/'source-payload.tar.gz')))
out.parent.mkdir(parents=True,exist_ok=True)
paths=list(dict.fromkeys(paths))
with tarfile.open(out,'w:gz') as t:
 for p in paths:
  data=p.read_bytes()
  if p.suffix in ['.py','.sh','.md','.txt','.json','.yaml','.svg','.html']:
   data=data.decode('utf-8-sig').replace('\r\n','\n').encode('utf-8')
  if p.suffix in ['.py','.sh','.md','.txt','.json','.yaml']:data=data.rstrip()+b'\n'
  if p.suffix in ['.svg','.html']:
   data=('\n'.join(line.rstrip() for line in data.decode('utf-8').splitlines())+'\n').encode('utf-8')
  relative=p.relative_to(root)
  assert not {'private','upstream','__pycache__'}.intersection(relative.parts)
  name=relative.as_posix()
  item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644;t.addfile(item,io.BytesIO(data))
manifest={'files':[p.relative_to(root).as_posix() for p in paths],'bytes':out.stat().st_size}
(base/'source-payload-manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'files':len(paths),'bytes':out.stat().st_size}))
