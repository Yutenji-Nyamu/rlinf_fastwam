"""Verify conversion against an already captured, explicitly controlled recovery fixture."""
import json,sys,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(b/'data'))
from prepare_collected_successes import prepare
from build_visual_pair import prepare_source
from robotwin50_pipeline import episode_data
out=b/'results/collected-conversion-check-1203';out.mkdir(exist_ok=True)
fixture=out/'controlled-test-input.json'
fixture.write_text(json.dumps(dict(complete=True,fixture='controlled_recovery_validation_not_natural_collection',
    episodes=[dict(task='place_a2b_left',training_segments=[dict(run=str(b/'results/recovery-1203-02'),phase='teacher')])])))
result=prepare(fixture,d/'source_manifest.json',out/'converted')
manifest=json.loads((out/'converted/source_manifest.json').read_text());cfg=manifest['sources'][0]
source=prepare_source(cfg);_,table,state,action,native,_=episode_data(cfg,source,0)
assert len(state)==len(action)==1193 and native['state_alignment_max_error']==0
result.update(frames=len(state),action_space='actual_qpos14',source='controlled_fixture_only',
              native_format=cfg['native_format'],events=native['events'],cuda_initialized=False)
(out/'receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
