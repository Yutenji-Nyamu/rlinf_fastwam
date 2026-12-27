"""One released Ora action chunk from live images, proprioception and the task."""
import sys,os,json,time
import numpy as np
from pathlib import Path
from orapolicy import Inputs,load_weights,cropped_logits,predict
def main(path,device):
    inputter=Inputs(path)
    model=cropped_logits(load_weights(path,device),inputter.base)
    if len(sys.argv)==4:
        from readout import install
        install(model,Path(sys.argv[3]))
    print('READY183',flush=True)
    for row in sys.stdin:
        request=json.loads(row)
        start=time.monotonic()
        with np.load(request['obs'])as z:
            tcp=z['tcp'];rgb=z['rgb'];text=request['text']
            feed=inputter.encode(rgb,tcp,text)
            ids,scores=predict(model,feed,inputter.base,device)
            if not np.isfinite(scores).all():raise ValueError('non-finite logits')
            raw=inputter.raw(tcp,ids)
            np.savez_compressed(request['pred'],ids=ids,scores=scores.astype('f'),raw=raw)
        result={'seconds':round(time.monotonic()-start,3),'ids':ids.tolist(),'n_in':feed['input_ids'].shape[-1]}
        print('ANS183 '+json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
