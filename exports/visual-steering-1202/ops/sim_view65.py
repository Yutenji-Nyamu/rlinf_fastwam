"""Inspect matched native and candidate head views at the same pose, and paired actions."""
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image


def inspect(folder):
    steps=sorted(int(f.stem[3:]) for f in folder.glob('act*.npy'))
    assert steps and steps[0]==0
    by_scene=[[] for _ in range(4)]
    angles=[0,1,2,3,4,5,7,8,9,10,11,12]
    def rms(x):
        return float(np.degrees(np.sqrt(np.mean(x.astype(float)**2))))
    for step in steps:
        with np.load(folder/f'input{step}.npz') as f:
            head=f['main']
            if step==0:
                states=f['state']
                assert np.allclose(states[:4],states[4:])
                assert f['labels'][:4].tolist()==f['labels'][4:].tolist()
                initial=float(abs(head[:4].astype(float)-head[4:]).mean())
        mixed=np.load(folder/f'candidate{step}.npy')
        anchor=np.load(folder/f'anchor{step}.npy')
        act=np.load(folder/f'act{step}.npy')
        if not step:
            assert np.array_equal(act[4:],act[:4])
            continue
        for i in range(4):
            diff=abs(mixed[i].astype('f')-head[i+4])
            by_scene[i].append(dict(step=step,mae=float(diff.mean()),p95=float(np.percentile(diff,95)),
                large=float((diff.max(-1)>30).mean()),same_state_deg=rms((act[i+4]-anchor[i+4])[:,angles]),
                arms_diverged_deg=rms((act[i+4]-act[i])[:,angles])))
    summary=dict(prefix=50,start_rgb_mae=initial,steps=steps,scenes=by_scene)
    if (folder/'completed-waves.jsonl').exists():
        rows=json.loads((folder/'completed-waves.jsonl').read_text().splitlines()[-1])['rows']
        assert [r['layout'] for r in rows[:4]]==[r['layout'] for r in rows[4:]]
        summary['paired']=[dict(layout=rows[i]["layout"],native=rows[i]['success'],candidate=rows[i+4]['success'],
                           steps=[rows[i]['actions'],rows[i+4]['actions']])for i in range(4)]
    with zipfile.ZipFile(folder/'comparison.zip','w')as gallery:
        for i,vals in enumerate(by_scene):
            if 'paired' in summary:
                vals=[r for r in vals if r['step']<summary['paired'][i]['steps'][1]]
            for view,step in [('early',steps[1]),('peak',max(vals,key=lambda x:x['same_state_deg'])['step']),('late',steps[-1])]:
                with np.load(folder/f'input{step}.npz') as f:orig=f['main']
                candidate=np.load(folder/f'candidate{step}.npy')[i]
                for name,rgb in [('native',orig[i]),('same',orig[i+4]),('rt',candidate)]:
                    fp=io.BytesIO()
                    Image.fromarray(rgb).save(fp,'JPEG',quality=94)
                    gallery.writestr(f'{i}-{view}-{name}.jpg',fp.getvalue())
    (folder/'comparison.json').write_text(json.dumps(summary,indent=2))
    print('waves',len(steps),summary.get('paired'),[(round(np.mean([v['mae']for v in vs]),2),round(np.mean([v['same_state_deg']for v in vs]),2)) for vs in by_scene])


if __name__=='__main__':
    import sys
    inspect(Path(sys.argv[1]))
