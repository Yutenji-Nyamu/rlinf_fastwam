"""Read-only counterfactual check. Reuse the deployed CPU grad187 forward with paired target inputs.
Run on a live matching 50k segment with four arguments as in grad187 and an exposure table.
No writes to weights or caches. No optimizer. Keep GPU hidden."""
from pathlib import Path
import sys,os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
here=Path(__file__).resolve().parent
table_file=Path(sys.argv.pop())
ref=(here/'grad187.py').read_text()
head=ref.split('draws=np.load(')[0]
assert head.count('torch.manual_seed(185+ix+64*(update-7000))')==1
head=head.replace('torch.manual_seed(185+ix+64*(update-7000))','torch.manual_seed(143)')
body=head.split('    grads=[torch.autograd.grad')[0]+'''    return losses,pred,truth,lab,mask,kv,real
'''
exec(compile(body,'cpu-pair-forward','exec'))
# Use only active, local, verified two-way prompts. Pick in a deterministic order before seeing model gains.
import hashlib,collections
refs=read(table_file)['rows']
metas={r['name']:r for r in read(H.parent/'joint/follow/180000.json')['rows']}
groups=collections.defaultdict(list)
for row in refs:
    meta=metas[row['name']]
    if 'order' in meta['stage']: continue
    i,j=[r['k']for r in row['branches']]
    if min(slots[i],slots[j])<0 or min(i,j)<NEW:continue
    if meta['slot']!=row['slot']:continue
    if not all(v['mandatory'] for v in row['branches']):continue
    groups[meta['stage'][0]].append((meta['name'],i,j,meta['slot']-1,meta['col']))
names=['main','space','absolute','relative','pair']
print('active', {t:len(v) for t,v in groups.items()},flush=True)
def gradset():
    return [[torch.zeros_like(p)for p in params] for k in names]
G=gradset()
reports=[]
def stats(grad,base):
    den=sum(x.square().sum().item() for x in base)**.5
    num=sum(x.square().sum().item() for x in grad)**.5
    dot=sum((x*y).sum().item() for x,y in zip(grad,base))
    return dict(ratio=num/den,cos=dot/(num*den)if num>0 else None,dot_over_base2=dot/den**2)
for t,group in sorted(groups.items()):
    for name,i,j,at,col in sorted(group,key=lambda r:hashlib.sha256(r[0].encode()).digest())[:5]:
        ids=np.array([i,j])
        chosen=np.zeros((2,160,14),bool)
        arm=slice(col,col+6)
        chosen[:,at,arm]=True
        assert min(table_n[1][i],table_n[1][j])>at
        a,pa,ya,la,ma,ka,va=run(0)
        b,pb,yb,lb,mb,kb,vb=run(1)
        if not torch.equal(ka[:,:,:,:968][:,:,:,ma[:968],:],kb[:,:,:,:968][:,:,:,mb[:968],:]) or not torch.equal(ma,mb):
            print('skip different prefix',name,flush=True)
            continue
        # Translation of normalized pose commands to the same six physical joint angles.
        delta=(yb-ya)[0,at,arm].detach()
        got=(pb-pa)[0,at,arm]
        assert torch.linalg.vector_norm(delta)>1.e-5
        gain=(got.detach()@delta/delta.square().sum()).item()
        def metric(t1,t2):
            dif=(t2-t1).abs().float()
            return dif.square().mean().sqrt().item()
        pair_loss=(got-delta).square().mean()
        losses=[(x+y)/2 for x,y in zip(a,b)]+[pair_loss]
        grads=[torch.autograd.grad(v,params,retain_graph=k+1<len(names),allow_unused=True)for k,v in enumerate(losses)]
        for dst,src in zip(G,grads):
            for u,v in zip(dst,src):
                if v is not None:u.add_(v)
        both=la['visible']&lb['visible']
        diffs=[metric(la['features'][0,z],lb['features'][0,z])if both[0,z].all()else None for z in range(5)]
        report=dict(name=name,t=t,slot=at+1,arm=col,gain=gain,
            space_main=stats(grads[1],grads[0]),space_pair=stats(grads[1],grads[4]),
            main_pair=stats(grads[0],grads[4]),teacher_rms=diffs)
        reports.append(report)
        print('PAIR',json.dumps(report),flush=True)
        del a,b,pa,pb,ka,kb,got,pair_loss,grads,losses
if not reports:sys.exit("No matched pairs")
print('TOTAL',json.dumps(dict(pairs=len(reports),
    against_pair={k:stats(G[n],G[4])for n,k in enumerate(names[:-1])},
    against_main={k:stats(G[n],G[0])for n,k in enumerate(names[1:],1)})),flush=True)
