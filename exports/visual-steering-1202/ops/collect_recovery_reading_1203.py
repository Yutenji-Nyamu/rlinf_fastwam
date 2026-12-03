"""Package a few real annotated recovery frames for review."""
import json,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
r=b/'results/recovery-1203-02'
d=Path('/data2/chenyiteng/visual-steering-20261203/recovery-1203-02')
assert (d/'EXPORT_COMPLETE.json').is_file()
episode=json.loads((d/'export/episode.json').read_text())
samples=[json.loads(line) for line in (d/'export/samples.jsonl').read_text().splitlines()]
pair=episode['event_pairs'][0]
selected=sorted(set([0,int(pair['grasp_frame']),min(int(pair['release_frame']),len(samples)-1)]))
record=dict(episode=episode,frames=[samples[i] for i in selected],
            teacher=json.loads((r/'teacher_program.executed.json').read_text()),
            receipt=json.loads((r/'receipt.json').read_text()),
            lerobot=json.loads((d/'lerobot/SAMPLE_COMPLETE.json').read_text()),
            loader=json.loads((b/'results/recovery-loader.json').read_text()))
counts={phase:sum(bool(line.strip()) for line in (r/'native_steps'/phase/'steps.jsonl').read_text().splitlines())
        for phase in ['prefix_replay','perturbation','teacher']}
assert sum(counts.values())==record['receipt']['final_status']['take_action_cnt']
record['actual_execution_counts']=counts
record['original_receipt_note']='The original receipt policy_actions=147 and policy_status describe the reference rollout; this recovery replays 100 of those actions and calls no VLA.'
(b/'results/recovery-example-1203.json').write_text(json.dumps(record,indent=2))
with tarfile.open(b/'results/recovery-reading-1203.tar','w') as archive:
    archive.add(b/'results/recovery-example-1203.json',arcname='recovery-example-1203.json')
    archive.add(b/'results/recovery-loader.json',arcname='recovery-loader.json')
    for name in ['before-controlled-perturbation-head.png','replay-entry-head.png','final-head.png']:
        archive.add(r/name,arcname=name)
    for i in selected:
        for label in ['head-raw','head-marked']:
            p=d/'export/images'/f'frame-{i:06d}'/(label+'.png')
            archive.add(p,arcname=f'frame-{i:06d}-{label}.png')
print(json.dumps(dict(frames=len(samples),selected=selected,event_pairs=episode['event_pairs'],
                     bundle=str(b/'results/recovery-reading-1203.tar'))))
