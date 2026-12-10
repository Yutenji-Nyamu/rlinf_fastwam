"""Stage evaluated weights and provenance for the existing public backup catalog."""
import os
from pathlib import Path

import requests
from modelscope_archive import B, HUB, OWNER, BRANCH, digest, place, write
from size_runtime import EVALUATION
from size_official_cohort import read

REPO=OWNER+'/SidneyXie-pi05_robotwin-backup'
STAGE=B/'size-ranking-1207/sorting-ties-public'
SPECS=(
    ('prompt-task-256-cspd-adamw-step-50000','prompts/blocks_ranking_size/rows256-adamw-step50000','size_prompt.pt','256-row AdamW soft prompt'),
    ('action-expert-raw-step-46000','experts/blocks_ranking_size/action-expert-step46000','actor/model_state_dict/full_weights.pt','action expert'),
)

def prepare():
    url=HUB+'/models/'+REPO
    http=requests.Session()
    http.trust_env=False
    card=http.get(url+'/resolve/master/README.md',timeout=45)
    card.raise_for_status()
    existing=card.content.decode('utf-8')
    rows=[]
    for label,sub,rel,title in SPECS:
        run=EVALUATION/(label+'-train-origin192-v1')/'formal/A'
        score=read(run/'summary.json');source=Path(score['checkpoint'])
        outcomes={p.parent.name:read(p) for p in run.glob('seed-*/result.json')}
        assert score['n']==len(outcomes)==192 and score['success']==sum(x['native_success'] for x in outcomes.values())==140
        meta=read(source/'size_policy.json')
        folder=STAGE/sub
        place(source/rel,folder/rel)
        sha=digest(source/rel)
        assert os.path.samestat((source/rel).stat(),(folder/rel).stat()) or digest(folder/rel)==sha
        meta['base_model']='native'
        if 'trained_from' in meta:meta['trained_from']='native'
        write(folder/'size_policy.json',meta)
        row=dict(title=title,folder=sub,file=rel,bytes=(folder/rel).stat().st_size,sha256=sha,step=meta['step'],
                 task='blocks_ranking_size',cohort_sha256=score['language_protocol'],success=140,n=192,
                 parameters=786432 if meta['kind']=='prompt' else None)
        write(folder/'evaluation.json',dict(**row,episodes={k:bool(v['native_success']) for k,v in sorted(outcomes.items())}))
        (folder/'README.md').write_text(f'# {title}\n\nTrained by this project on 50 official clean sorting demonstrations from the SidneyXie RoboTwin multi-task base. Bare evaluation achieved 140/192 on the frozen training-origin cohort. '+('Only the two task prompt tables are stored here. Load them with the converted base.' if meta['kind']=='prompt' else 'Only the action expert was trainable. The file contains the complete inference state dict. The original base supplies configuration and normalization.')+f'\n\nFrom the [inference checkout]({BRANCH}), follow [environment setup]({BRANCH}/environment/RUN.md). From the checkout root run:\n\n```bash\npython tools/replay_input.py --native-model /path/to/native --policy-weights /path/to/mirror/{sub}/{rel}\n```\n\nSHA-256: `{sha}`. [Original model](https://huggingface.co/SidneyXie/pi05_robotwin).\n')
        rows.append(row)
    head='## Sorting policies on the 192-scene cohort'
    if head not in existing:
        existing=existing.rstrip()+'\n\n'+head+'\n\n'+''.join(f"- [{r['title']}]({url}/files?path={r['folder']}) — step {r['step']}, 140/192.\n" for r in rows)
    (STAGE/'README.md').write_text(existing)
    return rows

if __name__=='__main__':
    prepare()
