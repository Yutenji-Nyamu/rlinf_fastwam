"""Separate requested target, policy response and downstream execution. CPU read-only, run after a live receipt."""
from pack187 import *
from tools183 import link
from arm183 import angular
def loss(e,v):
    p,r,op=v
    z=np.asarray(e['values'])
    kind=e['target']
    d=1000*np.linalg.norm(p-z) if kind=='xyz' else np.linalg.norm(angular(r@link(*z).T))*180/np.pi if kind=='rotation'else abs(np.clip(op,0,1)-z[0])
    return round(float(d),4)
def row(folder):
    completed=(folder/'result.json').exists()
    result=read(folder/'result.json') if completed else read(folder/'trace.json')
    history=result['history'] if completed else result
    state=np.load(folder/'executed.npz')['states'] if completed else None
    attempts=[]
    for k,h in enumerate(history):
        r=h['answer']
        if r['decision']!='edit':continue
        probe=dict(call=h['call'],version=h['version'],requested_style=r['style'],channel=h['channel'],requested=len(r['edits']))
        attempts.append(probe)
        if k+1==len(history):
            probe['status']='pending';continue
        following=history[k+1]
        assert following['start']==h['start'] and following['call']==h['call'] and following['noise']==h['noise']
        packet=read(folder/f'frame-{k+1:03d}.json')
        if packet['issue']:
            probe.update(status='invalid',feedback=packet['issue']);continue
        before=np.load(folder/f'frame-{k:03d}.npy')
        after=np.load(folder/f'frame-{k+1:03d}.npy')
        accepted=following['answer']['decision']=='accept'
        probe.update(status='accepted' if accepted else 'revised_again',new_channel=following['channel'],goals=len(following['goals']),fields=[])
        for e in r['edits']:
            arm=('left','right').index(e['arm']);s=e['slot']
            def at(a):return pose(arm,a[s-1].reshape(2,-1)[arm])
            a,b=loss(e,at(before)),loss(e,at(after))
            time_slot=h['start']+s
            vals=dict(slot=s,arm=e['arm'],field=e['target'],unit={'opening':'opening_0_to_1','rotation':'deg','xyz':'mm'}[e['target']],
                   before=a,after=b,closer=b<a,observed=None)
            if accepted and completed and time_slot<len(state):
                actual=state[time_slot]
                tcp=actual[26:].reshape(2,7)[arm]
                # Gripper state in the archive denotes command, not measured mechanical gap.
                vals['observed']=loss(e,measured(tcp,actual[arm*7+6]))
                if e['target']=='opening':vals['observation']='command'
            probe['fields'].append(vals)
    return dict(key=folder.name,completed=completed,edits=attempts)
if __name__=='__main__':
    print(json.dumps([row(f.parent)for f in sorted((HERE/'v2/live').glob('*/trace.json'))],ensure_ascii=False))
