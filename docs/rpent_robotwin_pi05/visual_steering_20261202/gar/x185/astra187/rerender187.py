"""Paired CPU forward. Keep attempts rejected by IK separate from true model calls."""
from guided187 import *
from free187 import convert,STYLE,pi_unpack
def candidates(out,k,v,style=5):
    from tools183 import link
    from arm183 import angular
    values=[]
    for edit in k['edits']:
        j=edit['slot']-1;i=('left','right').index(edit['arm'])
        goal=np.array(edit['values']);field=edit['target']
        scores={}
        for mode,cmd in v.items():
            p,r,grip=pose(i,cmd[j].reshape(2,-1)[i])
            err=np.linalg.norm(p-goal)*1000 if field=='xyz' else abs(np.clip(grip,0,1)-goal[0])if field=='opening'else np.linalg.norm(angular(r@link(*goal).T))*180/np.pi
            scores[mode]=round(float(err),4)
        values.append(dict(target=field,slot=j+1,errors=scores))
    return values
def run2(side,net):
    target=HERE/'v2/probes'
    target.mkdir(exist_ok=True)
    for ticket in sorted((HERE/'v2/spool').glob('*-'+side+'.*.answer')):
        record=read(ticket)
        if record['decision']!='edit':continue
        data=read(ticket.with_suffix('.query'))
        if 'Executed 0 commands.' not in data['plan']or data['version']!=1:continue
        key=ticket.name.split('.')[0];t,s,_=key.split('-')
        path=(PI if side=='pi'else F/'autonomous')/t/'5'/s
        receipt=read(path/'result.json')
        z=np.load(path/'tape.npz')
        cmd=z['raw'][0]
        try:items=convert(side,cmd,record['edits']);kind='requested'
        except ValueError as err:
            put(target/(key+'-rejected.json'),dict(error=str(err),request=record))
            print(key,'rejected',str(err),flush=True)
            # A real 6-target width probe. Separate from the supervisor's rejected request.
            if side!='pi':continue
            kind='width_probe'
            record=dict(edits=[dict(target='opening',arm='right',slot=h,values=[1.]) for h in (105,110,115,120,125,130)],style='keep')
            items=convert(side,cmd,record['edits'])
        if side=='pi':
            _,bits,r=pi_unpack([dict(gar=dict(channel=5,available=len(items),goals=items))])
            cells=int(bits.sum())
        else:
            from goals186 import sparse
            _,bits=sparse(None,items);cells=int(bits.sum())
        assert record['style']in ('keep','normal')
        start=time.monotonic()
        before,after=net(z,0,z['states'][0],z['images'][0],receipt['text'],receipt['events'][0]['request']['noise_seed'],items)
        row=dict(kind=kind,side=side,key=key,source=ticket.name,edits=record['edits'],goals=items,cells=cells,
            seconds=round(time.monotonic()-start,3),max_change=float(abs(before-after).max()),
            errors=candidates(None,record,dict(control=before,guided=after)))
        np.savez_compressed(target/(key+'-'+kind+'.npz'),before=before,after=after)
        put(target/(key+'-'+kind+'.json'),row)
        print(key,kind,len(items),cells,row['max_change'],flush=True)
if __name__=='__main__':
    side=sys.argv[1]
    if side=='pi':
        from piguided187 import load_pi
        net=load_pi()
    else:net=build_x()
    run2(side,net)
