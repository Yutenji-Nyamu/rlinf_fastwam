import torch,time,json
torch.set_num_threads(1)
from curobo.types.base import TensorDeviceType
from curobo.util.sample_lib import SampleLib,SampleConfig,HaltonSampleLib
p=SampleConfig(28,6,tensor_args=TensorDeviceType('cpu'),sample_ratio={'stomp':1.0},seed=25,n_knots=5)
def fresh():return SampleLib(p), HaltonSampleLib(SampleConfig(28,6,tensor_args=p.tensor_args,fixed_samples=False,seed=2567,filter_coeffs=None))
def sample(a,m):
    return a.get_samples([25],base_seed=0).clone(),m.get_samples([1]).clone()
a,m=fresh(); old=fresh(); rows=[]
for i in range(32):
    b,q=sample(*fresh())
    g=m.halton_generator;g._int_gen.manual_seed(g._seed);g._index_buffer=None
    m.samples=None;m.sample_shape=0;m.seed=g._seed
    z,k=sample(a,m)
    u,v=sample(*old)
    rows.append([torch.equal(z,b),torch.equal(q,k),torch.equal(u,b),torch.equal(q,v)])
print(json.dumps(dict(n=len(rows),matches=dict(zip(('table','mean','table_old','mean_old'),map(sum,zip(*rows)))),cuda=torch.cuda.is_initialized())))
