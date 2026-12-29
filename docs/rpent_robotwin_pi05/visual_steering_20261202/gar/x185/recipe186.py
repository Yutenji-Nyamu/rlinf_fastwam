"""Build the B256 trainer from the verified B128 deployment, in its own directory."""
from pathlib import Path
import hashlib
import json


def read(b, name):
    s=(b/name).read_bytes()
    assert hashlib.sha256(s).hexdigest()==json.loads((b/'released185.json').read_bytes())[name]
    return s.decode()


def edit(s,*pairs):
    for a,b in pairs:
        if a not in s:
            raise ValueError(a)
        s=s.replace(a,b)
    return s


def build(b,d):
    assert b.resolve()!=d.resolve()
    v=read(b,'train185.py')
    v=v[:v.index('def accumulate(')]+v[v.index('def worker('):]
    v=v[:v.index('def rates(')]+'''def rates(i):
    import math
    if i<500:
        return 0.,1e-5,1e-4
    f = ((i+1-500)/500 if i<1000 else .1+.45*(1+math.cos(math.pi*(i+1-1000)/29000)))
    return 1e-4*f,1e-5*f,1e-4*f


'''+v[v.index('def save('):]
    both=[('ids,state,action,mask,valid =','ids,state,action,mask,valid,*labels ='),
          ('p,a,m,v=(torch.from_numpy','p,a,m,v,*aux=(torch.from_numpy'),
          ('(state,action,mask,valid))','(state,action,mask,valid,*labels))'),('%500','%250')]
    v=edit(v,*both,('from xmodel import GAR, load','''from xmodel import load
    from joint186 import Joint, restore, reader, labels_cpu, accumulate
    from prefix186 import reuse_prefix'''),
        ('VERS = 185','VERS = 186'),('PROBE = 4','PROBE = 16'),('MICROS = (64,','MICROS = (128, 64,'),
        ('handoff182/x185b128','handoff182/x186'),('<=60000','<=30000'),('54000','27000'),
        ("['batch']==128","['batch']==256"),('batch=128,version','batch=256,version'),
        ("['accumulation']==64","['accumulation']==128"),('64//micro','128//micro'),("'global',128","'global',256"),
        ('real 128 batch','real 256 batch'),('500-step boundary','250-step boundary'),('16x4, global batch held at 128','16x8, global batch held at 256'),
        ('table = cached(proc,base,keys,rank,fd,probe,micro)','table = reuse_prefix(proc,base,keys,rank,fd,probe,micro,cached)'),
        ('raw = GAR(base,200)','raw = Joint(base,200)'),("raw.load_state_dict(ck['model'])","restore(raw,ck)"),
        ("at = RUN/f'step-","from joint186 import save_parts\n    at = RUN/f'step-"),
        ('dict(model=model.state_dict(),step=step','dict(**save_parts(model),step=step'),
        ('data = Windows()', '''class Labeled(Windows):
        def batch(self,i,rank):
            base=super().batch(i,rank)
            return (*base,*labels_cpu(self.source,base[0]))
    data=Labeled()
    data.source=reader(rank)
    if probe:
        old_space=next(raw.space186.parameters()).detach().clone()'''),
        ('lr = rates(([0,999,1499,1999][i]) if probe else i)', '''schedule_i=([0,499,749,999][min(i,3)] if probe else i)
        lr = rates(schedule_i)'''),
        ('a,m,v,micro)','a,m,v,micro,aux,schedule_i)'),
        ('recent.append(sum(metrics))','recent.append(sum(metrics[:3]))'),
        ('parts=metrics,loss=recent[-1]','parts=metrics,loss=sum(metrics),action=recent[-1]'),
        ("write(D/f'probe-rank",'''import hashlib
        assert (old_space!=next(raw.space186.parameters())).any()
        h=hashlib.sha256()
        for p in raw.parameters():
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
        write(D/f'probe-rank'''),
        ('sample=raw.mask_proj','parameter_sha=h.hexdigest(),sample=raw.mask_proj'),
        ("assert records[0]['sample']", "assert records[0]['parameter_sha']==records[1]['parameter_sha']\n        assert records[0]['sample']"),
        ("import check185","import check186data as check185"))
    loader=edit(read(b,'loader185.py'),*both,('len(ids)==64','len(ids)==128'),('BATCH==128','BATCH==256'),
        ('micro!=64','micro not in t.MICROS'),('gpu_context,p,a,m,v=','gpu_context,p,a,m,v,*aux='),
        ('if probe:','if probe and i<2:'),('zip((p,a,m,v),rows)','zip((p,a,m,v,*aux),rows)'),('B128','B256'))
    model=edit(read(b,'xmodel.py'),("ck['version'] == 185","ck['version'] == 186"))
    for name,src in [('train185.py',v),('xmodel.py',model),('loader185.py',loader)]:
        compile(src,name,'exec')
        (d/name).write_text(src)


if __name__=='__main__':
    dest=Path(__file__).resolve().parent
    build(dest.parent/'x185b128',dest)
