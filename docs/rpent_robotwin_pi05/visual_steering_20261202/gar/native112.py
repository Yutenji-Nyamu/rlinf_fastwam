from prepare_cabinet import RAW,SOURCE,load_native,calibration_at
import pyarrow.parquet as pq, numpy as np, json
from action_bridge import project
def read(i):
    cols=pq.read_table(RAW/f"data/chunk-000/episode_{i:06d}.parquet",columns=['observation.state','action'],use_threads=False)
    s,a=[np.stack(c.to_pylist())for c in cols.columns]
    nat=load_native(SOURCE,i,s,a)
    idx=nat['indices']
    return [s.tolist(),[np.asarray(nat['arms'][k]['tcp'])[idx,:3].tolist() for k in ('left','right')]]
if __name__=='__main__':
    print(json.dumps([read(i) for i in range(50)]))
