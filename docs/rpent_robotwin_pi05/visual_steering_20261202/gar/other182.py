"""Check a fixed first-contact function on two other checkpoints, same scene bank."""
from grip182 import *
from vision181 import H
def refine(row):
    return change_axis(row) and row['ratio']>=1.4
if __name__=='__main__':
    os.nice(12)
    cal=calibrate();selected={};summary={}
    for r in read(H/'matrix175.json')['records']:
        step=int(r['checkpoint'].split('_')[-1])
        if step==90000:continue
        assert step in (84500,100000)
        n=gap=skip=edited=0
        for root in sorted((H/'rollouts'/r['label']/'formal/A').glob('seed-*')):
            segment=json.loads((root/'chunks.jsonl').read_text().splitlines()[0])
            assert segment['start']==0
            n+=1
            if segment['gar']['goals']:skip+=1;continue
            cam=read(root/'initial.json')['camera']
            rgb,_,_,cmd=inputs(root,0)
            d=projection(rgb,cam,cmd,cal)
            if refine(d):
                seed=int(root.name.split('-')[-1]);edited+=1
                tag=str(step)+'-'+r['style']+'-'+str(seed)
                selected[tag]=dict(style=r['style'],seed=seed,label=r['label'],from_direct=False,
                    committed=int(segment['end']),geometry=d)
                gap+=int(segment['end']!=100)
        assert n==192
        summary[str(step)+'-'+r['style']]=dict(n=n,no_raw=skip,early=gap,change=edited)
    assert len(summary)==8
    (A/'unseen182.json').write_text(json.dumps(dict(selected=selected,summary=summary),allow_nan=False))
    print(len(selected),summary,flush=True)
