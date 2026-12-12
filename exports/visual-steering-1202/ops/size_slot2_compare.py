"""Write a single self-contained local replay page from recorded decision frames."""
import json
from pathlib import Path
import argparse

def collect(ev):
    import base64
    import concurrent.futures
    import io
    import numpy as np
    from PIL import Image
    def read(path):
        return json.loads(path.read_bytes())
    labels={'base':'base','ae':'action-expert-raw-step-46000','one':'prompt-task-256-cspd-adamw-step-50000',**{r:'slot2-privileged-'+r for r in ('final','best','early')}}
    dirs={k:ev/(v+'-train-origin192-v1')/'formal/A' for k,v in labels.items()}
    def geometry(d):
     with np.load(d/'scorer.npz') as f: return f['step_xyz_tcp_grip_qpos']
    def grid(item):
     name,s=item
     p=dirs[name]/f'seed-{s}'
     r=read(p/'result.json')
     chunks=[json.loads(l) for l in (p/'chunks.jsonl').read_text().splitlines()]
     events=read(p/'slot-events.json')['events'] if (p/'slot-events.json').exists() else []
     trace=geometry(p)
     a=trace[:,1:10].reshape(-1,3,3)
     heights=a[:,:,2]-a[0,:,2]
     diffs=np.diff(a[:,:,:2],axis=1)*1000
     order=[s for s in (0,1,2) if heights[:,s].max()>.025]
     starts=[int(np.argmax(heights[:,s]>.025))+1 if s in order else None for s in (0,1,2)]
     frames=[]
     for c in chunks:
        with np.load(p/f"input-{c['start']:04}.npz") as f:
            i=Image.fromarray(f['head'])
        buf=io.BytesIO()
        i.save(buf,format="JPEG",quality=91,subsampling=0)
        frames.append(dict(t=c['start'],route=c.get('route',[]),img='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))
     frames.append(dict(t=r['steps'],route=['end'],img='data:image/png;base64,'+base64.b64encode((p/'final.png').read_bytes()).decode()))
     return dict(seed=s,name=name,goal=r['goal'],success=r['native_success'],steps=r['steps'],frames=frames,events=events,
        d=np.round(diffs,2).tolist(),lift=starts,grip=trace[-1,16:18].round(3).tolist())

    cases=[(key,s) for s in (24,35,110,135,14,192,205,44) for key in labels]
    with concurrent.futures.ThreadPoolExecutor(4) as workers:
        return list(workers.map(grid,cases))


def render(rows, destination):
    items={(r['seed'],r['name']):r for r in rows}
    assert len(items)==len(rows)
    for seed in {x for x,_ in items}:
        group=[r for r in rows if r['seed']==seed]
        assert len({r['goal'] for r in group})==1 and len(group)==6
        assert all(len(r["d"])==r["steps"] and r['frames'][0]['t']==0 for r in group)
    for row in rows:
        row.pop('xy',None)
    template=Path(__file__).with_name('size_slot2_compare.html').read_text(encoding='utf8')
    text=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    destination.write_text(template.replace('__DATA__',text),encoding='utf8')
    print(destination.name,len(items),sum(len(r['frames'])for r in rows),destination.stat().st_size)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    cli.add_argument('inputs',type=Path,nargs='*')
    cli.add_argument('--eval-root',type=Path)
    args=cli.parse_args()
    if bool(args.inputs)==bool(args.eval_root):
        cli.error("Specify either the evaluation root or exported frame records")
    rows=collect(args.eval_root) if args.eval_root else [row for p in args.inputs for row in json.loads(p.read_bytes())]
    render(rows,args.output)
