"""CPU export of one labeled real episode per task, using the training renderer."""
import hashlib,json,sys,tarfile,time
from pathlib import Path
from PIL import Image
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(b/'data'),str(b/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from robotwin50_language import validate_labels,training_text
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance

ZH={'adjust_bottle':'扶正瓶子','beat_block_hammer':'用锤敲块','blocks_ranking_rgb':'按颜色排列积木','blocks_ranking_size':'按尺寸排列积木','click_alarmclock':'按闹钟','click_bell':'按铃','dump_bin_bigbin':'倒入大桶','grab_roller':'拿起滚筒','handover_block':'双手交接积木','handover_mic':'双手交接麦克风','hanging_mug':'挂杯子','lift_pot':'抬锅','move_can_pot':'移动罐子与锅','move_pillbottle_pad':'药瓶移到垫上','move_playingcard_away':'移开扑克牌','move_stapler_pad':'订书机移到垫上','open_laptop':'打开笔记本','open_microwave':'打开微波炉','pick_diverse_bottles':'拿起不同瓶子','pick_dual_bottles':'双手拿瓶子','place_a2b_left':'A放到B左侧','place_a2b_right':'A放到B右侧','place_bread_basket':'面包放入篮子','place_bread_skillet':'面包放入煎锅','place_burger_fries':'摆放汉堡与薯条','place_can_basket':'罐子放入篮子','place_cans_plasticbox':'罐子放入塑料盒','place_container_plate':'容器放到盘上','place_dual_shoes':'摆放两只鞋','place_empty_cup':'摆放空杯','place_fan':'摆放风扇','place_mouse_pad':'鼠标放到垫上','place_object_basket':'物品放入篮子','place_object_scale':'物品放到秤上','place_object_stand':'物品放到架上','place_phone_stand':'手机放到支架','place_shoe':'摆放鞋子','press_stapler':'按订书机','put_bottles_dustbin':'瓶子放入垃圾桶','put_object_cabinet':'物品放入柜子','rotate_qrcode':'转动二维码','scan_object':'扫描物品','shake_bottle':'晃动瓶子','shake_bottle_horizontally':'水平晃动瓶子','stack_blocks_three':'堆三块积木','stack_blocks_two':'堆两块积木','stack_bowls_three':'叠三个碗','stack_bowls_two':'叠两个碗','stamp_seal':'盖章','turn_switch':'转动开关'}
manifest=json.loads((d/'source_manifest.json').read_text())
out=b/'results/label-gallery-1204';(out/'images').mkdir(parents=True,exist_ok=True)
tasks=[];issues=[]
for config in sorted(manifest['sources'],key=lambda x:x['name']):
    task=config['name'];paths=sorted((d/'annotations'/task).glob('episode_*.json'))
    valid=[p for p in paths if not json.loads(p.read_text()).get('visual_semantics_pending')]
    assert valid,task
    # First available complete label; no quality-based selection.
    path=valid[0];labels=json.loads(path.read_text());ep=int(labels['episode_index'])
    source=prepare_source(config);_,table,state,action,native,prompts=episode_data(config,source,ep)
    segments=validate_labels(labels,task,ep,len(prompts));rows=[]
    for i,segment in enumerate(segments):
        start,end=segment['start_frame'],segment['end_frame'];frames=[]
        for frame in sorted({start,(start+end)//2,end}):
            raw=decode_image(table[HEAD][frame].as_py(),source['root'])
            guidance=frame_geometry(native,frame,segment,raw,segments)
            marked=render_guidance(raw,guidance)
            images={}
            for kind,array in [('raw',raw),('marked',marked)]:
                name=f'images/{task}-{ep:06d}-{frame:04d}-{kind}.webp'
                Image.fromarray(array).save(out/name,format='WEBP',quality=90,method=4)
                images[kind]=name
            frames.append(dict(frame=frame,images=images,guidance=guidance,
                               state14=state[frame].tolist(),action14=action[frame].tolist(),
                               model_text=training_text(prompts[frame],segment['instruction'])))
        rows.append(dict(index=i,**segment,samples=frames))
    tasks.append(dict(task=task,title=ZH[task],episode=ep,frames=len(prompts),
                      original_instruction=prompts[0],label_count=len(valid),expected=50,
                      provenance=labels['provenance'],label_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      original_label=labels,segments=rows))
    print(json.dumps(dict(task=task,episode=ep,segments=len(rows))),flush=True)
assert len(tasks)==50
data=dict(generated_at=time.time(),tasks=tasks,selection='first_complete_labeled_episode_per_task',
          label_count=sum(t['label_count'] for t in tasks),total_expected=2500,
          renderer='gr00t2-points-v1',issues=issues)
(out/'gallery.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
with tarfile.open(b/'results/label-gallery-1204.tar.gz','w:gz') as tar:
    for p in sorted(out.rglob('*')):
        if p.is_file():tar.add(p,arcname=p.relative_to(out))
print(json.dumps(dict(tasks=50,segments=sum(len(t['segments']) for t in tasks),
                     labels=data['label_count'],bytes=(b/'results/label-gallery-1204.tar.gz').stat().st_size,
                     archive=str(b/'results/label-gallery-1204.tar.gz'))))
