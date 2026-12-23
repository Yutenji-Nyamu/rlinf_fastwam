"""Real retained frames only. Test the six input sources before the new camera pass."""
from switch155 import M,G,B,read,write
from pathlib import Path
import sys,numpy as np
from build159 import directory
def check(w):
    h=directory(w,12);sys.path.insert(0,str(h))
    import train142 as tr,style_data152 as ds
    import torch
    torch.set_num_threads(1)
    _,c=tr.prepare('check')
    c.data.num_workers=0
    bank=ds.metadata(c)
    info=bank.info
    old={r['key']:r for r in read(M/'frames155/manifest.json')}
    prev={}
    local={}
    ids=[0,1,13460,18823,20068,20080,20081,20082]
    for k,(j,i,drop) in enumerate(bank.pairs,ds.NEW):
        r=info[j]
        key=r['key'];style=r['style'];t=r['starts'][i]
        if style=='follow':
            if t!=r['anchor'] or r['stage']in prev:continue
            with np.load(M/'follow-bank154'/(r['group']+'.npz'))as z:rgb=z['rgb']
            prev[r['stage']]=1
        elif style=='recovery':
            if r.get('legacy'):
                f=M/'cameras'/(r['legacy']+'.npz')
                if not f.is_file()or t!=101 or 'legacy'in prev:continue
                with np.load(f)as z:rgb=np.stack([z[n][1]for n in ('head','left_wrist','right_wrist')])
                prev['legacy']=1
            else:
                if i!=0 or style in prev:continue
                rgb=np.load(M/'frames152'/(key+'-rgb.npy'),mmap_mode='r')[0].copy()
                prev[style]=1
        else:
            if t not in (old[key]['starts'][4],old[key]['starts'][-1])or (style,drop,t==r['stop']-1)in prev:continue
            rgb=np.load(M/'frames155'/(key+'-rgb.npy'),mmap_mode='r')[old[key]['starts'].index(t)].copy()
            prev[style,drop,t==r['stop']-1]=1
        q=np.load(M/'dense158/state'/(key+'.npy'))
        if j not in local:local[j]=({},q)
        local[j][0][t]=rgb
        ids.append(k)
    assert len(ids)>=24 and len({info[j]['style']for j in local})==5
    oldread=ds.Sources.__getitem__
    count=[]
    def sample(self,k):
        if k<ds.RAW:return oldread(self,k)
        j,i,drop=self.map[k-ds.RAW]
        self.arr[j]=local[j]
        r=self.rows[j]
        t=r['starts'][i]
        x=oldread(self,k)
        n=min(50,r['stop']-t);z=x['action'].numpy();q=self.arr[j][1]
        assert np.array_equal(q[t+1:t+1+n],z[:n])and np.all(z[n:]==q[t+n])
        assert x['prompt'].startswith('Style: ')==(not drop and r['style']in ds.STYLES)
        count.append(n)
        return x
    ds.Sources.__getitem__=sample
    ds.Render.index=lambda self,i:int(ids[i%len(ids)])
    rows=0
    for rank in (0,1):
        feed,_=ds.loader(c,2,rank)
        it=iter(feed)
        for step in range(2):
            obs,y,n,k=next(it)
            keys=[ids[i%len(ids)] for i in range(step*w+rank,(step+1)*w,2)]
            assert np.array_equal(k,keys) and tuple(y.shape)==(w//2,50,32)
            assert np.isfinite(y).all()and np.all(np.asarray(n)>=1)
            rows+=len(y)
        del it
    assert 1 in count and 50 in count
    data=dict(batch=w,actual_rows=rows,unique=len(ids),channels=np.bincount(ds.channel_index(bank)[ids],minlength=11).tolist(),min_valid=min(count),max_valid=max(count),follow_stages=5,extended_regrasp=True)
    write(h/'real159.json',data);print('OK',data)
if __name__=='__main__':
    if sys.argv[1]=='run':check(int(sys.argv[2]))
    else:
        from run152 import PY,env
        import subprocess
        res=[]
        for w in (32,64):
            h=directory(w,12)
            subprocess.run([PY,'-Bu',__file__,'run',str(w)],env=dict(env(h),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),cwd=B,check=True)
            res.append(read(h/'real159.json'))
        write(M/'real159.json',res)
