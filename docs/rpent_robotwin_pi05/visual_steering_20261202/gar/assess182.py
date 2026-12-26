"""Paired grasp diagnostics. Count accept/reject explicitly. Invalid edits preserve the proposal."""
from other182 import refine
from grip182 import A,read,change_axis
import json
root=A/'contact-tests'
def cell(k,mode):
    f=root/k/(mode+'.json')
    return read(f)if f.is_file()else {}
def compare(tags,mode):
    rows=[]
    for k in tags:
        x,y=[cell(k,m)for m in ['original',mode]]
        assert x['valid']and x['error']<1e-5
        changed=bool(y['valid'])
        rows.append(dict(tag=k,old=x['held'],new=y['held']if changed else x['held'],changed=changed,
                         old_mm=x['height_mm'],new_mm=y.get('height_mm'),error=x['error']))
    return dict(count=len(rows),original=sum(a['old']for a in rows),held=sum(a['new']for a in rows),
                rescued=sum(a['new']and not a['old']for a in rows),
                lost=sum(a['old']and not a['new']for a in rows),
                retained=sum(not a['changed']for a in rows),max_error=max(a['error']for a in rows),rows=rows)
def report():
    checks=read(A/'alarms182.json');p=read(A/'projected182.json')
    picked=[r['tag']for r in checks['problem']if r['issue']in ('fall','empty_grip')]
    large=[k for k,r in p.items()if change_axis(r)]
    keep=[k for k,r in p.items()if refine(r)]
    assert len(picked)==6 and len(large)==111 and len(keep)==80
    q={k:compare(picked,k)for k in ('z','p','a','pa','zpa','early_pa')}
    q['same_scene']=compare(read(A/'contact-control.json'),'pa')
    q['descent']=compare(large,'pa')
    q['before']=compare(large,'early_pa')
    q['shape']=compare(keep,'early_pa')
    cases=read(A/'unseen182.json')
    for step in (84500,100000):
        names=[k for k in cases['selected']if k.startswith(str(step)+'-')]
        q[str(step)]=compare(names,'early_pa')
    for k,v in q.items():print(k,*[v[l]for l in ['count','original','held','rescued','lost','retained','max_error']])
    summary=dict(primary=checks,tests=q,transfer=cases['summary'],unique_replays=len(list(root.glob('*/*.json'))))
    (A/'approach182.json').write_text(json.dumps(summary,separators=(',',':')))
if __name__=='__main__':report()
