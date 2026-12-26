"""Compare moving both cans together to a separate lift inside each transport interval."""
from select182 import trajectory,events,read,write,A,root,np,hashlib,sys
from variant182 import transfer
def compare(x,kind):
    key=x['key']
    p=A/'carry182'/kind
    receipt=p/(key+'.json')
    if not receipt.exists():return
    q=read(receipt)
    return {k:q[k]for k in ('k','seed','ok','why','stable','success','info_ok','spans','n','peak') if k in q}
def rank(x,v):
    with np.load(trajectory(dict(x,carry=v)))as y:
        d=root(3,x['i'])
        m=read(d/'meta.json')
        with np.load(d/'base.npz')as z:
            release=[m['runs'][i][-1][0]-1 for i in (0,1)]
            drift=max(float(np.linalg.norm(y['w'][a,i,:3]-z['w'][a,i,:3]))*1000 for i,a in enumerate(release))
        err=max(abs(p['mid']-47.)for p in compare(x,v)['spans'])
        return max(drift,err)
def main(apply):
    source=A/'study.json';backup=A/'preLift182.json'
    catalog=read(backup if backup.is_file()else source)
    selected=[r for r in catalog['items']if r['t']==3 and r['style']=='lift_high']
    assert len(selected)==47
    trials={kind:[v for x in selected if(v:=compare(x,kind))] for kind in ['inward','vertical_late','inward_late','r82_late','r112_late','r65_late']}
    for k,rows in trials.items():
        print(k,len(rows),sum(bool(x['ok']) for x in rows),flush=True)
    options=['inward_late','r82_late','r112_late','r65_late']
    updated=[];diffs=[]
    for r in selected:
        key=r['key']
        valid=[k for k in options if (compare(r,k)or{}).get('ok')]
        if not valid:continue
        kind=min(valid,key=lambda v:rank(r,v))
        row=compare(r,kind)
        if not row or not row['ok']:continue
        assert row['seed']==r['seed']and row['n']==r['n']and row['k']==key
        new=dict(r,carry=kind)
        target=root(3,r['i'])
        receipt=read(A/'carry182'/kind/(key+'.json'))
        assert all(receipt[k]for k in ('success','stable','info_ok'))
        raw=np.load(target/'q.npy')
        m=read(target/'meta.json')
        with np.load(trajectory(new))as y,np.load(target/'base.npz')as base:
            assert y['q'].shape==base['q'].shape==(r['n']+1,14)
            assert json.loads(json.dumps(events(y['q'],3)))==r['events']
            assert np.array_equal(y['act'][:,[6,13]],base['act'][:,[6,13]])
            for j,sp in enumerate(receipt['spans']):
                a,c,b=[sp[k]for k in ('start','center','end')]
                col=slice(7*j,7*j+6)
                # Open and close timing, before and after the transport, stay fixed.
                assert b<m['runs'][j][-1][0]and a>=m['runs'][j][0][1]
                assert np.array_equal(y['act'][:a,col],base['act'][:a,col])
                assert np.array_equal(y['act'][b-1:,col],base['act'][b-1:,col])
                end=m['runs'][j][-1][0]-1
                diffs.append(dict(seed=r['seed'],hand=j,mid=sp['mid'],
                   before_open_mm=round(float(np.linalg.norm(y['w'][end,j,:3]-base['w'][end,j,:3]))*1000,3),
                   final_mm=round(float(np.linalg.norm(y['after'][j,:3]-base['after'][j,:3]))*1000,3)))
            assert r['goal']==receipt['spans'][0]['center']
            d=y['act'][r['goal']-1,:6]-raw[r['goal'],:6]
            new.update(control=hashlib.sha256(y['act'].tobytes()).hexdigest(),drift=receipt['drift'],
                carry_span=[[s['start'],s['center'],s['end']]for s in receipt['spans']],
                dz_mm=round(receipt['spans'][0]['dz'],1),delta_deg=round(float(np.max(abs(d))*180/np.pi),2))
            assert new['control']!=r['control']
            r.update(new);updated.append(key)
    write(A/'two-can182.json',dict(trials=trials,used={r['key']:r['carry']for r in selected if r.get('carry')},positions=diffs))
    print('qualified',len(updated),flush=True)
    for key in ['mid','before_open_mm','final_mm']:
        if diffs:print(key,*np.round(np.quantile([x[key]for x in diffs],[0,.5,.95,1]),3),flush=True)
    if apply:
        assert len(updated)==len(selected)
        assert len({(x['t'],x['seed'],x['control'])for x in catalog['items']})==len(catalog['items'])
        if read(source)==catalog:return
        assert not backup.exists()
        assert not any((A/'frames'/key/'pass.json').exists()for key in updated)
        assert read(A/'foreground.json')['name']in ('probe_five','filmtest')
        write(backup,read(source))
        write(source,catalog)
        assert read(source)==catalog
        print('committed',len(updated),flush=True)
if __name__=='__main__':
    import json
    main('--admit' in sys.argv)
