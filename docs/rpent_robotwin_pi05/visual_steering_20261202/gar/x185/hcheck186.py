"""Control variable test in the RT2 environment. Compare unmodified cuRobo
to the private constant cache, including RNG state, reset and later draws.
"""
from pathlib import Path
import sys,os,time,json,statistics
import torch
from curobo.util.sample_lib import HaltonGenerator as HG
from curobo.types.base import TensorDeviceType
import hcache186 as opt
from unittest.mock import patch

def main(out):
    cpu=not os.environ.get('CUDA_VISIBLE_DEVICES')
    device='cpu' if cpu else 'cuda:0'
    dev=TensorDeviceType(device=torch.device(device))
    base=HG.__init__,HG.reset
    opt.enable()
    new=HG.__init__,HG.reset
    def run(fn,record=False):
        with patch.object(HG,'__init__',fn[0]),patch.object(HG,'reset',fn[1]):
            values=[]
            if not cpu:torch.cuda.synchronize()
            start=time.perf_counter()
            for i in range(32):
                obj=HG((6,12,24,48)[i%4],seed=(0,2567,123,13)[i//4%4],tensor_args=dev)
                if record:
                    values.extend([obj.range_b,obj.low_bounds,obj.proj_mat,obj.i_mat,obj._sample_buffer,
                        obj.get_gaussian_samples(35),obj.get_gaussian_samples(4),obj._int_gen.get_state()])
                if i%2==0:
                    obj.reset()
                    if record:
                        values.extend([obj._sample_buffer,obj.get_gaussian_samples(14),obj._int_gen.get_state()])
            if not cpu:torch.cuda.synchronize()
            return time.perf_counter()-start,values
    _,a0=run(base,True)
    _,a=run(base,True)
    _,b=run(new,True)
    for k,z in enumerate([a0,b]):
        mismatches=[(i,list(x.shape),str(x.dtype),int((x!=y).sum()),float((x-y).abs().max())) for i,(x,y) in enumerate(zip(a,z)) if not torch.equal(x,y)]
        print('differences',k,len(mismatches),mismatches[:6],flush=True)
    assert not mismatches
    trials=[run(f)[0] for f in (base,new,new,base)*3]
    def median(k):return statistics.median(v for j,v in enumerate(trials)if j%4 in k)
    result=dict(device=device,compared=len(a),exact=True,base=median((0,3)),cached=median((1,2)),samples_s=trials,stats=dict(opt.stats))
    print(result)
    out.write_text(json.dumps(result))

if __name__=='__main__':main(Path(sys.argv[1]))
