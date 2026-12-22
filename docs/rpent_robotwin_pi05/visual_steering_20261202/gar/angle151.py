"""Use the approved CPU inference setup of probe150, paired scene by paired scene."""
from pathlib import Path
source=(Path(__file__).resolve().parent/'probe150.py').read_text()
setup=source.split('    todo=')[0]
frame=source[source.index('            folder=data'):source.index('            goal=torch')]
trial="""
    ready=read(root/'train149a/mix143.json')['all']
    ref=np.load(here/'retimeinput151.npz')
    rows=[]
    with torch.inference_mode():
        for pair in read(here/'paired136.json')['rows']:
            k=pair['seed'];i=pair['episode'];mode='guided-k4';t=0
"""+frame+"""
            z=torch.randn((1,50,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)
            e=ready[i]['events'];q=ref[str(i)]
            def measure(indices,goals,mask):
                j=indices[-1]
                out=[]
                for delta in (-5.,0.,5.):
                    a=goals.copy()
                    a[0,indices,5]+=np.deg2rad(delta)
                    goal=torch.as_tensor(norm({'actions':a})['actions'],dtype=torch.float32)
                    u=render(net,state,pad,kv,z,goal,torch.as_tensor(mask))
                    v=net.output_transform({'actions':u,'state':obs.state})['actions'][0].cpu().numpy()
                    out.append(float(np.rad2deg(v[j,5])))
                return dict(target=round(float(np.rad2deg(goals[0,j,5])),4),positions=[int(x)+1 for x in indices],
                    values=[round(x,5)for x in out],response=round(out[-1]-out[0],5))
            row={'seed':k,'episode':i}
            indices=np.flatnonzero(m[0,:,5])
            if len(indices)==2:row['online']=measure(indices,y,m)
            a=np.zeros_like(y);b=np.zeros_like(m)
            ix=[e['approach'][1]-1,e['pick'][1]-1]
            if max(ix)<50:
                a[0,ix,:6]=q[ix,:6];b[0,ix,:6]=True
                row['two']=measure(ix,a,b)
                a[0,ix[0],:6]=0;b[0,ix[0],:6]=False
                row['pick']=measure(ix[-1:],a,b)
            rows.append(row); print('done',i,k,flush=True)
            (here/'angle151.json').write_text(json.dumps(rows,indent=1))
    print('DONE',len(rows),flush=True)
probe(False)
"""
exec(compile(setup+trial,'paired-angle','exec'))
