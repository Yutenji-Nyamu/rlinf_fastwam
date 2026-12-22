"""Count paired text examples in a single two-rank update, without using GPUs."""
from pathlib import Path
import sys,os,subprocess,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
D=G/'train152'
sys.path[:0]=[str(D),str(B/'training'),str(B/'rlinf'),str(B/'ops')]
if __name__=='__main__' and sys.argv[1]=='check':
    import time
    for _ in range(540):
        if (H/'frames152/manifest.json').is_file():break
        time.sleep(5)
    else:raise TimeoutError('waiting for validated archive')
    from gar_priority117 import PY
    os.execve(PY,[str(PY),'-Bu',__file__,'test'],dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=':'.join(sys.path[:4])))
import train142
import style_data152 as ds
import numpy as np,json
from collections import Counter,defaultdict

H=Path(__file__).resolve().parent
def audit():
    _,cfg=train142.prepare('check')
    data=ds.metadata(cfg)
    channels=ds.channel_index(data)
    by_scene=defaultdict(Counter)
    paired=0;encounters=0;paired_initial=0
    for step in range(3000):
        seen=defaultdict(set);initial=defaultdict(set)
        for rank in range(2):
            ids=np.array([data.index(step*32+i)for i in range(rank,32,2)])
            for f in ids[np.isin(channels[ids],[2,4,6])]:
                episode,pos,_=data.pairs[f-ds.NEW]
                sample=data.info[episode]
                seed,style=sample['seed'],sample['style']
                seen[seed].add(style)
                if pos==0:
                    initial[seed].add(style)
                    by_scene[seed][style]+=1
        n=sum(len(labels)>=2 for labels in seen.values())
        paired+=n>0;encounters+=n
        paired_initial+=any(len(labels)>=2 for labels in initial.values())
    assert len(by_scene)==34 and all(len(r)==3 for r in by_scene.values())
    result=dict(steps=3000,different_styles_one_scene=paired,initial_occurrences=by_scene,
                multiple_labels_first_observation=paired_initial,seen_pairs=encounters)
    print(paired,encounters,paired_initial,len(by_scene),sum(len(r)==3 for r in by_scene.values()),flush=True)
    (H/'coupling152.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':audit()
