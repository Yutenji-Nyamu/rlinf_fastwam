"""Verify native action arrays and H264 frame table against episode metadata. CPU only."""
import io,sys,json,zipfile,struct,statistics,collections
from pathlib import Path
import numpy as np
def frames(b):
    def get(b,tag):
        pos=0
        while pos+8<=len(b):
            n,k=struct.unpack_from('>I4s',b,pos)
            assert n>7 and n<=len(b)-pos
            if k==tag:return b[pos+8:pos+n]
            pos+=n
        raise ValueError(tag)
    for tag in (b'moov',b'trak',b'mdia',b'minf',b'stbl',b'stsz'):
        b=get(b,tag)
    return struct.unpack_from('>I',b,8)[0]
def inspect(fn):
    totals=collections.Counter()
    observations=[]
    with zipfile.ZipFile(fn)as z:
        cases=[n[:-len('review142.json')] for n in z.namelist()if n.endswith('/review142.json')]
        assert len(set(cases))==192
        for case in sorted(cases):
            r=json.loads(z.read(case+'review142.json'))
            t=r['steps']
            stamps=r['actual_rgb_steps']
            assert stamps[0]==0 and stamps[-1]==t
            stream=z.read(case+'review142.mp4')
            assert len(stream)==r['video_bytes']
            nf=frames(stream)
            assert nf==r['frames']==len(r['frame_steps']),(case,nf,r['frames'],len(r['frame_steps']))
            assert all(0<=x<=y<=t and x in stamps for x,y in r['frame_steps'])
            with np.load(io.BytesIO(z.read(case+'executed142.npz')),allow_pickle=False) as a:
                steps=a['step']
                assert len(steps)==t and np.all(np.diff(steps)==1)
                for n in ['issued14','qpos_target14','guide14','known14','left_tcp_xyz','right_tcp_xyz','object_xyz','drawer_xyz','handle_xyz','grip']:
                    d=a[n]
                    assert d.shape==(t,14 if n.endswith('14')else 2 if n=='grip'else 3)
                    if n!='guide14':assert np.isfinite(d).all(),(case,n)
            observations.append(len(set(stamps)))
            totals.update(episodes=1,steps=t,frames=nf,camera_times=len(set(stamps)),dense=int(len(set(stamps))>=t))
    return dict(totals,median_views=statistics.median(observations))
if __name__=='__main__':
    root=Path(sys.argv[1])
    source=json.loads((root/'groups.json').read_bytes())
    data={}
    for key,row in source['rows'].items():
        t=inspect(root/key)
        assert t['steps']==row['actions']
        data[key]=t
        print('checked',key,t['steps'],t['camera_times'],flush=True)
    assert sum(t['episodes']for t in data.values())==7872
    (Path(__file__).resolve().parent/'quality163.json').write_text(json.dumps(data,indent=1)+'\n')
