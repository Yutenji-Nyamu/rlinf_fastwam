"""CPU regression: concurrent RPC routing batches distinct rows and propagates errors."""
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
from batched_pi05 import BatchQueue, BatchedPi05, pack_requests


def main():
    sizes=[]
    def process(rows):
        sizes.append(len(rows))
        packed=pack_requests(rows)
        assert len(packed['task_descriptions'])==len(rows)
        return [dict(value=int(row['states'][0,0]),text=row['task_descriptions'][0]) for row in rows]
    service=BatchedPi05.__new__(BatchedPi05)
    service.batches=BatchQueue(process,max_batch=8,wait_ms=60)
    barrier=threading.Barrier(8)
    def send(i):
        row=dict(main_images=np.full((1,2,2,3),i,dtype=np.uint8),
                 wrist_images=np.zeros((1,2,2,2,3),dtype=np.uint8),extra_view_images=None,
                 states=np.full((1,14),i,dtype=np.float32),task_descriptions=[str(i)],
                 _collection_request=dict(noise_seed=i))
        barrier.wait()
        return service._dispatch('vla.predict',(row,None),{})
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            result=list(pool.map(send,range(8)))
        assert result==[dict(value=i,text=str(i)) for i in range(8)],result
        assert max(sizes)>1,sizes
    finally:service.batches.close()
    def failure(rows):raise ValueError('test failure')
    worker=BatchQueue(failure,2,1)
    try:
        try:worker.submit({})
        except ValueError as error:assert str(error)=='test failure'
        else:raise AssertionError('Missing worker exception')
    finally:worker.close()
    print(dict(concurrent_rpc_rows=8,batch_sizes=sizes,identity_preserved=True,error_propagated=True))


if __name__=='__main__':main()
