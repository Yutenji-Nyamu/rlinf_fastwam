from pathlib import Path
import base64,sys,json,pyarrow.parquet as pq,io
from PIL import Image
p=Path(json.loads((Path(sys.argv[1])/'regrasp-v1/clean-pools.json').read_bytes())['raw'][0]['root'])
cols=['observation.state','action','observation.images.cam_high']
s,t,frames=pq.read_table(p/'data/chunk-000/episode_000000.parquet',columns=cols,use_threads=False).columns
def take(i):
    raw=frames[i].as_py()
    b=raw.get('bytes') or (p/raw['path']).read_bytes()
    im=Image.open(io.BytesIO(b))
    return (im.size,im.format,base64.b64encode(b).decode())
starts=[1,101,151,201,221]
print(json.dumps({'s':s.to_pylist(),'t':t.to_pylist(),'starts':starts,'photos':{k:take(k) for i in starts for k in (i,i+25,i+50)}}))
