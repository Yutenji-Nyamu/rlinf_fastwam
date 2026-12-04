"""Apply the final pouring correction after main-session multi-frame inspection."""
import copy,json,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'data'))
from robotwin50_language import validate_labels
p=D/'annotations/dump_bin_bigbin/episode_000044.json';before=json.loads(p.read_text());after=copy.deepcopy(before)
s=next(s for s in after['segments'] if s['subtask_id']=='tip_and_pour')
assert (s['start_frame'],s['end_frame'])==(260,305)
event={'arm':'left','kind':'grasp','native_frame':222}
assert any(event in s['verified_events'] for s in after['segments'])
s['operation_points']=[];s['verified_events']=[event]
why='Main-session inspection of original/marked frames 0,29,59,96,135,178,223,241,260,282,306,325,344 and source: right grasp/stage, left regrasp and continuous tipping. Replace the untracked rim contact target in frames260-305 with the verified held-object grasp222; no receiving-bin point or release is invented. Preserve intervals and language.'
stamp=time.time();after['provenance']['contact_semantics_adjudication']={'time':stamp,'adjudicator':'controlling Codex session','reason':why}
validate_labels(after,'dump_bin_bigbin',44,345)
backup=D/f'contact-adjudication-dump44-{time.time_ns()}.json';backup.write_text(json.dumps(before,ensure_ascii=False,indent=2))
assert json.loads(p.read_text())==before
tmp=p.with_suffix('.json.review-next');tmp.write_text(json.dumps(after,ensure_ascii=False,indent=2));tmp.replace(p)
row={'time':stamp,'task':'dump_bin_bigbin','episode':44,'changed':before['segments']!=after['segments'],'findings':why,
 'reviewer':'controlling Codex session; not an automated SDK response','backup':str(backup),'before':before,'after':after}
r=D/'annotation-review-1204/dump_bin_bigbin/episode_000044.review.json'
if not r.exists():r.write_text(json.dumps(row,ensure_ascii=False,indent=2))
(r.parent/'episode_000044.adjudication.json').write_text(json.dumps(row,ensure_ascii=False,indent=2))
(B/'results/dump44-adjudication-1204.json').write_text(json.dumps(row,ensure_ascii=False,indent=2))
print(json.dumps({'changed':row['changed'],'task':row['task'],'episode':44,'backup':str(backup)}))
