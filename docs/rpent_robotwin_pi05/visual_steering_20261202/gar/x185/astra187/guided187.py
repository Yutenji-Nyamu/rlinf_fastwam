from pack187 import *
def goals(side,draft,edits):
    out=[];seen=set()
    assert 1<=len(edits)<=4
    for e in edits:
        s=e['slot']; arm=e['arm'];i=('left','right').index(arm)
        assert type(s)==int and 1<=s<=160
        key=(s,i,'opening' in e)
        if key in seen:raise ValueError('overlapping target')
        seen.add(key)
        old=draft[s-1].reshape(2,-1)[i]
        if 'opening'in e:
            v=float(e['opening'])
            if not 0<=v<=1:raise ValueError('opening')
            goal=dict(slot=s,arm=arm,opening=v)if side=='x'else dict(slot=s,offset=7*i+6,values=[v])
        else:
            xyz=np.asarray(e['xyz'])
            assert xyz.shape==(3,) and np.isfinite(xyz).all()
            r=pose(i,old)[1]
            if side=='x':
                goal=dict(slot=s,arm=arm,xyz=(xyz-TOOL*r[:,0]).tolist())
            else:
                q,ep,er=ARMS[i].ik(xyz,r,old[:6],pad=TOOL,max_iter=48)
                if not np.isfinite([*q,ep,er]).all() or ep>.003 or er>.03:raise ValueError('IK residual')
                goal=dict(slot=s,offset=7*i,values=q.tolist())
        goal['role']='review_astra'
        out.append(goal)
    return out

def audit(candidates,edits):
    result=[]
    for edit in edits:
        i=('left','right').index(edit['arm']);slot=edit['slot']
        row={};target='opening'if 'opening'in edit else 'xyz'
        for k,d in candidates.items():
            p,r,op=pose(i,d[slot-1].reshape(2,-1)[i])
            row[k]=round(float(abs(op-edit[target])if target=='opening'else 1000*np.linalg.norm(p-edit[target])),4)
        result.append(dict(target=target,slot=slot,arm=edit['arm'],errors=row))
    return result
def rerender(key,network):
    decision=read(HERE/'reviews'/(key+'.json'))
    side=decision['policy']
    folder=HERE/'packets'/key
    receipt=read(folder/'manifest.json')
    checks=decision['decisions']
    assert all(x['input_sha']==receipt['frames'][i]['sha256'] for i,x in enumerate(checks))
    j=len(checks)-1
    saved=receipt['frames'][j]
    t,seed=receipt['t'],receipt['seed']
    edits=checks[-1]['edits']
    assert checks[-1]['decision']=='edit'
    d=(PI if side=='pi'else F/'autonomous')/str(t)/'5'/str(seed)
    result=read(d/'result.json')
    out=HERE/'cpu'/key;out.mkdir(exist_ok=True,parents=True)
    with np.load(d/'tape.npz')as archive:
        draft=archive['raw'][saved['raw']]
        points=goals(side,draft,edits)
        current=archive['states'][saved['start']]
        rgb=archive['images'][j]
        before,after=network(archive,j,current,rgb,result['text'],saved['noise'],points)
        assert before.shape==after.shape==draft.shape
        metrics=audit(dict(saved=draft,control=before,guided=after),edits)
        package,_=frame(result['text'],saved['start'],result['limit'],rgb,current,after,
                        archive['intrinsic'][j],archive['extrinsic'][j],prior=dict(edits=edits,note=checks[-1]['note']),version=2)
        put(out/'view-2.json',package)
        np.savez_compressed(out/'cpu.npz',guided=after,control=before)
    audit0=dict(key=key,source=checks[-1]['input_sha'],draft_index=j,noise=saved['noise'],edits=edits,goals=points,errors=metrics)
    put(out/'audit.json',audit0)
    return audit0
def run(side,network):
    for f in sorted((HERE/'reviews').glob('*-'+side+'.json')):
        if read(f)['status']!='regenerate' or (HERE/'cpu'/f.stem/'audit.json').is_file():continue
        try:print(f.stem,rerender(f.stem,network)['errors'],flush=True)
        except ValueError as err:print(f.stem,'invalid',str(err),flush=True)
def build_x():
    import torch
    assert not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    from xmodel import Engine
    from xdata import FK
    import infer185,goals186
    infer185.sparse=goals186.sparse
    from infer185 import predict
    net=Engine(P/'base',P/'run/step-050000.pt',device='cpu')
    fk=FK(P/'kinematics.npz')
    def execute(archive,j,current,rgb,text,noise,points):
        pair=[(dict(req=dict(noise_seed=noise,gar=dict(channel=5,goals=v)),ee=archive['inputs16'][j],text=text),rgb)for v in ([],points)]
        return predict(net,fk,pair,2)[:,:,:16]
    return execute
if __name__=='__main__':run('x',build_x())
