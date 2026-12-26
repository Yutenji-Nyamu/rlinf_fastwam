"""Additional test using the existing screen180 cabinet height limit, fixed before these trials."""
from vision181 import HERE,read,key,triggered,rootof,inputs,rail,fk,ARM
import json,csv,numpy as np
def measure():
    with (HERE/'vision181_cases.csv').open()as f:
        data={r['style']+'-'+r['seed']:r for r in csv.DictReader(f)}
    rows=[]
    for d in read(HERE/'scan.json'):
        if not triggered(d):continue
        t=d['seen'][-1]['start'];idx=d['seen'][-1]['rule']['action']
        root=rootof(d)
        head,wrists,q,plan=inputs(root,t)
        camera=read(root/'initial.json')['camera']
        pos=rail(head,camera)
        xyz=fk(ARM,plan[idx:idx+1,:6])[0]
        dz=xyz[2]-pos[2]
        row=data[key(d)]
        rows.append(dict(style=d['style'],seed=d['seed'],dz_mm=round(float(dz)*1e3,2),pass_height=bool(dz<.16),
                       direct=int(row['direct']),success=int(row['direct_open']),stable=int(row['direct_open_stable'])))
    print('all outliers',[r for r in rows if r['success']and not r['stable']])
    for passing in [True,False]:
        group=[r for r in rows if r['pass_height']==passing]
        print(passing,len(group),sum(r['success']for r in group),sum(r['stable']for r in group),sum(r['direct']for r in group))
    (HERE/'vision181_height.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':measure()
