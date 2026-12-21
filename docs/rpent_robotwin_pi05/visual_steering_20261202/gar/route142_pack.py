"""CPU only. Export a separate LeRobot 2.1 split using cabinet_collect113's schema and stats."""
import io
import sys
import json
import os
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[3]/'ops'))
from cabinet_collect113 import read,save,BASE,CAM
from route142_capture import valid


def convert(job):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from build_visual_pair import ImageStats,encoded_png,numeric_stats
    r,i,offset,dest,schema_source=job
    key=r['trace']
    cached=dest/f'annotations/episode_{i:06d}.json'
    stats_file=dest.parent/'stats'/f'{i:06d}.json'
    table_file=dest/f'data/chunk-000/episode_{i:06d}.parquet'
    if cached.exists() and stats_file.exists() and table_file.exists():
        record=read(cached)
        stats_meta=read(stats_file)
        if record['trace']==key and record['targets']==r['targets'] and stats_meta['digest']==hashlib.sha256(table_file.read_bytes()).hexdigest():
            return record,stats_meta['stats']
    path=ROOT/'cameras'/f'{key}.npz'
    assert valid(path,key)
    schema=pq.read_schema(schema_source)
    stats={}
    data={}
    with np.load(path,allow_pickle=False) as views, np.load(ROOT/'tapes'/f'{key}.npz',allow_pickle=False) as tape:
        m=json.loads(str(views['meta']))
        env=np.vstack([views['state'],views['action'][-1:]])
        issued=tape['commands'][r['cut']:].astype('f')
        n=len(issued)
        assert m['trace']==key and m['seed']==r['seed'] and m['cut']==r['cut']
        assert m.get('prefix_error',m['max_error'])<1e-5 and r['span']==[0,n] and m['end']==n+m['cut']
        assert np.array_equal(views['state'],env[:-1]) and np.array_equal(views['action'],env[1:])
        # Keep the actually issued release, even when success interrupts that controller tick.
        assert np.allclose(issued[:-1],env[1:-1],rtol=0,atol=2e-6)
        # The terminal tick may also truncate wrist or other dimensions. Match the measured
        # controller trajectory, rather than the unexecuted remainder of that command.
        assert np.array_equal(env,tape['sensors'][r['cut']:,-14:].astype('f'))
        for name,col in CAM.items():
            rgb=views[name]
            assert rgb.dtype==np.uint8 and rgb.shape==(n,240,320,3)
            st=ImageStats()
            data[col]=[]
            for frame in rgb:
                st.add(frame)
                packed=encoded_png(frame)
                check=packed['bytes'] if isinstance(packed,dict) else packed
                assert np.array_equal(np.asarray(Image.open(io.BytesIO(check))),frame)
                data[col].append(packed)
            stats[col]=st.result()
        labels=env[1:].copy()
        labels[-1,6]=issued[-1,6]
        numbers={'observation.state':env[:-1],'action':labels,
                 'timestamp':np.arange(n,dtype='f')/50,'frame_index':np.arange(n),
                 'episode_index':np.full(n,i),'task_index':np.full(n,i),'index':np.arange(offset,offset+n)}
        for col,x in numbers.items():
            assert np.isfinite(x).all()
            stats[col]={k:v if k=='count' else np.asarray(v).flatten().tolist() for k,v in numeric_stats(x).items()}
            data[col]=x.tolist()
    table=pa.Table.from_pydict(data,schema=schema)
    out=dest/f'data/chunk-000/episode_{i:06d}.parquet'
    pq.write_table(table,out)
    assert pq.read_table(out,use_threads=False).equals(table)
    record=dict(**r,source=key,command=m['text'],spans=[[0,n]],prefix=0,stop=n,success=True,
                issued=float(issued[-1,6]),received=float(env[-1,6]),sha256=m['sha256'],
                max_error=m['max_error'],prefix_error=m.get('prefix_error',m['max_error']),
                channel_error=m.get('channel_error',[m['max_error']]*28),action_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
    save(dest/f'annotations/episode_{i:06d}.json',record)
    info=dict(episode_index=i,stats=stats)
    save(stats_file,dict(digest=hashlib.sha256(out.read_bytes()).hexdigest(),stats=info))
    return record,info


def pack():
    import numpy as np
    from build_visual_pair import write_jsonl
    raw=Path(read(BASE)['raw'][0]['root'])
    index=read(ROOT/'route142_index.json')
    out=ROOT/'teachers'
    tag=hashlib.sha256((ROOT/'route142_index.json').read_bytes()).hexdigest()
    dest=ROOT/'teachers.building'
    if not out.exists():
        (dest/'data/chunk-000').mkdir(exist_ok=True,parents=True)
        (dest/'annotations').mkdir(exist_ok=True)
        rows=[]
        jobs=[]
        offset=0
        for i,r in enumerate(index['rows']):
            jobs.append((r,i,offset,dest,raw/'data/chunk-000/episode_000000.parquet'))
            rows.append(dict(pool='recovery142',episode=i,scene=r['trace'],spans=[r['span']],
                             root=str(out),offset=offset,events=r['targets'],prefix=0))
            offset+=r['span'][1]
        assert offset==1245 and len(rows)==19
        ready=[j for j in jobs if (ROOT/'cameras'/(j[0]['trace']+'.npz')).is_file()]
        if len(ready)!=len(jobs) and '--partial' not in sys.argv:raise ValueError('incomplete capture')
        with ProcessPoolExecutor(3) as workers:
            packed=list(workers.map(convert,ready))
        if len(ready)!=len(jobs):
            print('ready',len(ready),'waiting',len(jobs)-len(ready))
            return
        assert len(set(r['action_sha256'] for r,_ in packed))==len(rows)
        meta=dest/'meta'
        info=read(raw/'meta/info.json')
        assert info['fps']==50
        info.update(total_episodes=len(rows),total_frames=offset,total_tasks=len(rows),splits={'train':f'0:{len(rows)}'})
        for col in CAM.values():info['features'][col]['shape']=[3,240,320]
        save(meta/'info.json',info)
        write_jsonl(meta/'episodes.jsonl',[dict(episode_index=i,tasks=[r['command']],length=r['stop']) for i,(r,_) in enumerate(packed)])
        write_jsonl(meta/'tasks.jsonl',[dict(task_index=i,task=r['command']) for i,(r,_) in enumerate(packed)])
        write_jsonl(meta/'episodes_stats.jsonl',[s for _,s in packed])
        save(dest/'route142_manifest.json',dict(index_sha256=tag,rows=rows))
        dest.rename(out)
    manifest=read(out/'route142_manifest.json')
    assert manifest['index_sha256']==tag
    records=[read(out/f'annotations/episode_{i:06d}.json') for i in range(19)]
    summary=dict(trajectories=len(records),frames=sum(r['stop'] for r in records),images=sum(3*r['stop'] for r in records),
                 interrupted=sum(abs(r['received']-r['issued'])>.05 for r in records),
                 max_error=max(r['max_error'] for r in records),index_sha256=tag,
                 max_prefix=max(r['prefix_error'] for r in records),
                 channel_error=np.max([r['channel_error'] for r in records],axis=0).tolist())
    save(ROOT/'route142_pack.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    import fcntl
    with (ROOT/'route142_pack.lock').open('ab') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pack()
