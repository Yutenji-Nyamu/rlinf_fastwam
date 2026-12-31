"""Read-only privileged guide-count sensitivity. Reuse the deployed CPU grad187 forward with paired target inputs.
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
body=head.split('    main=guide182.weighted')[0]+'''    return clean_joints(noise,out,1.,scale,offset),a[...,:14]*scale+offset,mask,kv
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
# Test one arm with extra teacher anchors nearest the central target on either side.
# Fixed seed, common slots, same observations. Not a new official follow protocol.
with torch.no_grad():
    for t,group in sorted(groups.items()):
        for name,i,j,at,col in sorted(group,key=lambda r:hashlib.sha256(r[0].encode()).digest()):
            ids=np.array([i,j]); length=int(min(table_n[1][i],table_n[1][j]))
            if not 0<=at<length:continue
            arm=slice(col,col+6)
            order=sorted(range(length),key=lambda x:(abs(x-at),x))
            outs={}
            for count in (1,5,10,20,32):
                if length<count:continue
                chosen=np.zeros((2,160,14),bool)
                chosen[:,order[:count],arm]=True
                pa,ya,ma,ka=run(0);pb,yb,mb,kb=run(1)
                if count==1:
                    if not torch.equal(ma,mb) or not torch.equal(ka[:,:,:,ma[:968],:],kb[:,:,:,mb[:968],:]):break
                delta=(yb-ya)[0,at,arm].float()
                if delta.square().sum()<1.e-9:break
                got=(pb-pa)[0,at,arm].float()
                target_rmse=torch.stack([(p-y)[0,at,arm] for p,y in [(pa,ya),(pb,yb)]]).square().mean().sqrt()*180/np.pi
                outs[count]=[float(got@delta/delta.square().sum()),float(target_rmse)]
            if outs:print("DENSITY",json.dumps([name,at+1,outs]),flush=True)
print('DONE',flush=True)
