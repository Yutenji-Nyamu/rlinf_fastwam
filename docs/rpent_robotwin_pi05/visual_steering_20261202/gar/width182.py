"""Key the precision check by revision, horizon, width, condition and request shape."""
import torch,os
from width152 import cut

def predict(service,once,net,obs,z,goals,bits,active,channel,labels,audit):
    base,h,d=z.shape
    def ref():return once(net,obs,z,goals,bits)
    if active<1 or active>base or goals.shape!=bits.shape or goals.shape[:2]!=(base,h):
        raise ValueError('incompatible action or mask shape')
    if getattr(net.config,'action_horizon',None)!=h:raise ValueError('horizon mismatch')
    width=int(os.environ.get('GAR182_TRIAL_ROWS','12')) if h==160 else None
    if width not in (None,4,8,12,16):raise ValueError(width)
    if width==16:width=None
    for r in audit:r.update(network_rows=base,shadow4=False)
    if base!=16 or d!=32 or not width or active>width:return ref(),[base]
    # Two 160-step guided release requests differed at 12 rows. Keep native precision for every repair.
    if any(item.get('goals') for item in labels):return ref(),[base]
    # Each service owns one immutable checkpoint. Loading another must change the revision.
    revision=getattr(service,'checkpoint_sha256',None)
    if not revision:return ref(),[base]
    if not hasattr(service,'width180'):service.width180={}
    bank=service.width180
    key=(revision,id(net),h,d,str(z.device),str(z.dtype),str(net.action_in_proj.weight.dtype),
        channel,active,width)
    seen=bank.get(key,0)
    if seen<0:return ref(),[base]
    paired=seen<24 or seen%64==0
    expected=ref() if paired else None
    got=once(net,cut(obs,width),z[:width],goals[:width],bits[:width])
    if paired:
        ok=got.dtype==expected.dtype and torch.equal(got[:active],expected[:active])
        bank[key]=seen+1 if ok else -1
        for r in audit:r.update(shadow4=width==4,shadow_width=width,width_match=ok)
        return expected,[base,width]
    bank[key]=seen+1
    for r in audit:r.update(network_rows=width)
    return torch.cat((got,got[-1:].expand(base-width,*got.shape[1:]))),[width]

def test():
    from types import SimpleNamespace as NS
    service=NS(checkpoint_sha256='first')
    net=NS(config=NS(),action_in_proj=NS(weight=torch.zeros(1)))
    records=[]
    def call(h,n=1,change=False,c=5,hints=False):
        net.config.action_horizon=h
        z=torch.zeros(16,h,32);goals=z[:,:,:14];bits=goals.bool()
        def run(net,o,a,b,m):
            assert o.shape[0]==len(a)==len(b)==len(m)
            out=a.clone()
            if change and len(a)<16:out[n-1,-1,-1]=1
            return out
        out,counts=predict(service,run,net,z,z,goals,bits,n,c,[{'goals':[1]}if hints else {}],[{}])
        assert torch.equal(out,z)
        records.append(counts)
        return counts
    for h,b in ((160,12),):
        for k in [1,4,8,12]:assert call(h,n=k,change=True,hints=True)==[16]
        for i in range(24):assert call(h)==[16,b]
        for i in range(40):assert call(h)==[b]
        assert call(h,change=True,hints=True)==[16]
        assert call(h,change=True)==[16,b]
        assert call(h)==[16]
        assert call(h,b,True)==[16,b] and call(h,b)==[16]
        assert call(h,b+1)==[16]
    for h in (50,80,100,101,200):assert call(h)==[16]
    service.checkpoint_sha256='second'
    assert call(160)==[16,12] and call(160,c=6)==[16,12]
    del service.checkpoint_sha256
    assert call(160)==[16]
    print('pass',len(records))

if __name__=='__main__':test()
