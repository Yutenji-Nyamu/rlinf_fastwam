"""Measure the existing Pi05 model on real stored inputs, then check shared RPC."""
import argparse,json,os,time,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from batched_pi05 import BatchedPi05,REQUEST_KEY


def main():
    import torch
    from rpent.utils.rpc.http_rpc import HttpRpcServer,HttpRpcClient
    p=argparse.ArgumentParser();p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--rlinf-repo',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads(a.input.with_suffix('.json').read_text())
    with np.load(a.input,allow_pickle=False) as saved:base={k:saved[k].copy() for k in saved.files}
    base.update(extra_view_images=None,task_descriptions=meta['effective_instruction'])
    service=BatchedPi05(a.model_path,a.rlinf_repo,0,64,20,a.output/'batches.jsonl')
    rows=[{**base,REQUEST_KEY:dict(noise_seed=1000+i,call=i,task='benchmark')} for i in range(64)]
    measurements=[];one=None
    for size in (1,8,16,32,64):
        try:
            torch.cuda.reset_peak_memory_stats()
            service._predict_group(rows[:size])
            values=[]
            for _ in range(3):
                start=time.monotonic();out=service._predict_group(rows[:size]);values.append(time.monotonic()-start)
            if size==1:one=out[0]['action'].copy()
            row=dict(batch=size,seconds=float(np.median(values)),observations_per_second=size/float(np.median(values)),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                first_row_rmse_vs_b1=float(np.sqrt(np.mean((out[0]['action']-one)**2))))
            measurements.append(row);print(json.dumps(row),flush=True)
            (a.output/'progress.json').write_text(json.dumps(measurements,indent=2))
            # Retain room for simultaneous simulator render contexts on this GPU.
            if row['peak_reserved_gib']>torch.cuda.get_device_properties(0).total_memory/2**30*.70:break
        except torch.OutOfMemoryError:
            measurements.append(dict(batch=size,oom=True));torch.cuda.empty_cache();break
    HttpRpcServer.request_queue_size=128
    server=HttpRpcServer(('127.0.0.1',0),service._dispatch)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    barrier=threading.Barrier(8)
    def call(i):
        client=HttpRpcClient(f'http://127.0.0.1:{server.server_address[1]}');barrier.wait()
        return client.call('vla.predict',args=(rows[i],None),timeout_s=120)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:received=list(pool.map(call,range(8)))
        assert all(v['request']==rows[i][REQUEST_KEY] for i,v in enumerate(received))
        rpc=dict(requests=8,batch_ids=[v['batch_id'] for v in received],sizes=[v['batch_size'] for v in received],
                 first_row_rmse_vs_b1=float(np.sqrt(np.mean((received[0]['action']-one)**2))))
        assert max(rpc['sizes'])>1,rpc
    finally:server.shutdown();server.server_close();service.close()
    valid=[v for v in measurements if not v.get('oom')]
    best=max(valid,key=lambda v:v['observations_per_second'])
    report=dict(time=time.time(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                gpu=torch.cuda.get_device_name(),memory_total_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                measurements=measurements,selected_inference_batch=best['batch'],rpc=rpc)
    (a.output/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
