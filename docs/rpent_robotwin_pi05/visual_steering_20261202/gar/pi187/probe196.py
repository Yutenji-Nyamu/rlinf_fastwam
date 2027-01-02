"""CPU-only microbenchmark. Run as a file in a separate, single-threaded OpenPI process."""
import torch,time,statistics as st,dataclasses as dc,json,sys
import openpi.models.model as mod
from openpi.shared import array_typing as at
torch.set_num_threads(1)
names=['base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb']
x=torch.randint(0,256,(16,224,224,3),dtype=torch.uint8,generator=torch.Generator().manual_seed(196))
data=dict(image_mask={k:torch.ones(16,dtype=torch.bool)for k in names},state=torch.zeros(16,32),tokenized_prompt=torch.ones(16,200,dtype=torch.int32),tokenized_prompt_mask=torch.ones(16,200,dtype=torch.bool))
def trial():
 r=[]
 for j in range(17):
  batch=dict(**data,image={k:x for k in names})
  start=time.perf_counter()
  a=mod.Observation.from_dict(batch);t=time.perf_counter()
  b=dc.replace(a);c=dc.replace(b);end=time.perf_counter()
  if j>=3:r.append([(t-start)*1000,(end-t)*1000])
  assert all(torch.equal(a.images[k],c.images[k]) for k in names)
 return [round(st.median(x),4)for x in zip(*r)],c
import inspect
def fast(self,checker):
 f=sys._getframe(1)
 while f is not None:
  if f.f_globals.get('__name__') in ('jax._src.tree_util','flax.nnx.transforms.compilation'):return None
  f=f.f_back
 return at._original_check_dataclass_annotations(self,checker)
orig=at.jaxtyping._decorator._check_dataclass_annotations
assert 'inspect.stack()' in inspect.getsource(orig)
def deep(n,f):
 if n:return deep(n-1,f)
 return f()
def check(fastpath):
 at.jaxtyping._decorator._check_dataclass_annotations=fast if fastpath else orig
 tests=[]
 for ctx in ('jax._src.tree_util','flax.nnx.transforms.compilation','unrelated'):
  box=dict(__name__=ctx)
  exec('def relay(fn):return fn()',box)
  calls=[]
  def probe(*a):calls.append(1)
  old=at._original_check_dataclass_annotations
  try:
   at._original_check_dataclass_annotations=probe
   box['relay'](lambda:at.jaxtyping._decorator._check_dataclass_annotations(None,None))
  finally:at._original_check_dataclass_annotations=old
  tests.append(len(calls))
 assert tests==[0,0,1]
 batch=dict(**data,image={k:x for k in names})
 obj=mod.Observation.from_dict(batch)
 try:dc.replace(obj,state='invalid')
 except Exception as e:kind=type(e).__name__
 else:kind='accepted'
 return kind
out=[]
for alt in [False,True,True,False]:
 kind=check(alt)
 r,c=deep(28,trial)
 if not out:ref=c
 assert all(torch.equal(c.images[k],ref.images[k])for k in names)and torch.equal(c.state,ref.state)
 out.append([*r,kind])
at.jaxtyping._decorator._check_dataclass_annotations=orig
print('SUMMARY',json.dumps(out))
