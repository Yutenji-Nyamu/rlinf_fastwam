"""Optional data overlay for a *new* job. No alterations to the style 80k job."""
import sys,json,hashlib,subprocess,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
BANK=H/'follow-bank154'
def extend(root,info):
    # Reuse the hidden-prompt visual key from exactly the same pre-branch observation.
    doc=json.loads((root/'follow-bank154/manifest.json').read_bytes())
    assert doc['base_hash']==hashlib.sha256((root/'frames152/manifest.json').read_bytes()).hexdigest()
    return info+[dict(key=r['name'],starts=[0],stop=r['steps'],style='follow',text=r['text'],branch=k,
                      tag='follow',targets=[(n,r['offset'])for n in r['events']],stage=r['stage'])
                  for r in doc['pairs']for k in (0,1)]
def fetch(folder,r):
    with np.load(folder.parent/'follow-bank154'/(r['key']+'.npz')) as z:
        return z['rgb'][None],np.vstack([z['state'],z['actions'][r['branch']]])
def make(src):
    def edit(x,y,n=1):
        nonlocal src
        if src.count(x)!=n:raise RuntimeError((x,src.count(x)))
        src=src.replace(x,y)
    edit("r['style']=='recovery'", "r['style'] in ('recovery','follow')",3)
    edit("self.arr[j]=tuple","self.arr[j]=__import__('mix_follow154').fetch(self.h,r) if r['style']=='follow'else tuple")
    edit('        self.rec=[]','        self.rec=[];self.follow=[]')
    edit('                    self.rec.append(pos+i)',"""                    if r['style']=='follow':
                        self.follow.append(pos+i)
                        continue
                    self.rec.append(pos+i)""")
    edit('        mode=int(rng.integers(5))',"""        if self.follow:
            pick=np.random.default_rng([154,self.seed,self.start+ix])
            if pick.integers(32)==0:return int(self.follow[pick.integers(len(self.follow))])
        mode=int(rng.integers(5))""")
    edit("    return json.loads(x)","    return __import__('mix_follow154').extend(Path(cfg.actor.retry_root148),json.loads(x))")
    edit("channels[i]=9 if", "channels[i]=10 if style=='follow' else 9 if")
    edit("minlength=10","minlength=11")
    edit("stats.get('channels152',[0]*10)","stats.get('channels152',[0]*11)")
    edit("bins[8:].sum()","bins[8:10].sum()")
    edit("    old=stats.get","    stats['follow']=stats.get('follow',0)+int(bins[10])\n    old=stats.get")
    compile(src,'style_data152.py','exec')
    return src
def aliases(root,table):
    info=json.loads((root/'frames152/manifest.json').read_bytes())
    entries=table(info)
    rows={(info[j]['key'],info[j]['starts'][i]):idx for idx,(j,i,drop) in enumerate(entries) if drop or info[j]['style']=='recovery'}
    doc=json.loads((root/'follow-bank154/manifest.json').read_bytes())
    assert doc['base_hash']==hashlib.sha256((root/'frames152/manifest.json').read_bytes()).hexdigest()
    return [rows[r['key'],r['start']] for r in doc['pairs'] for _ in range(2)]
def mount(cache):
    # Both branches have *identical* image, state and text. The action mask stays indexed separately.
    return cache.replace('def locate(k):',"""from style_data152 import table
from mix_follow154 import aliases
_ALIAS=aliases(Path(__file__).resolve().parent.parent/'review146',table)
_GATE=NEW+len(table(__import__('json').loads((Path(__file__).resolve().parent.parent/'review146/frames152/manifest.json').read_bytes())))
def locate(k):
    if k>=_GATE:return 4,_ALIAS[k-_GATE]""").replace('ids[i]-base for i in pos','locate(ids[i])[1]for i in pos')
def setup():
    import shutil
    old=H.parent/'train152'
    stage=H.parent/'follow-preview154'
    stage.mkdir(exist_ok=True)
    for f in old.iterdir():
        if f.suffix not in ('.py','.json'):continue
        if f.name=='style_data152.py':(stage/f.name).write_text(make(f.read_text()))
        elif f.name=='style_cache152.py':(stage/f.name).write_text(mount(f.read_text()))
        elif f.name=='train142.py':
            source=f.read_text().replace("def main(mode):","def main(mode):\n    raise RuntimeError('Dataset preview only')")
            (stage/f.name).write_text(source)
        else:shutil.copy2(f,stage/f.name)
    shutil.copy2(__file__,stage/'mix_follow154.py')
    return stage
def verify():
    sys.path.insert(0,str(H.parent/'follow-preview154'))
    import train142 as tr,style_data152 as style,style_cache152 as cache
    j,cfg=tr.prepare('run')
    bank=style.metadata(cfg)
    s=style.Sources(H/'frames152',bank.info,bank.pairs,None)
    doc=json.loads((BANK/'manifest.json').read_bytes())
    assert len(bank.follow)==doc['count']
    def compare(x,y):
        assert x['prompt']==y['prompt'] and not x['prompt'].startswith('Style:')
        for k in x:
            if k not in ('prompt','action'):assert np.array_equal(x[k],y[k])
    for j,r in enumerate(doc['pairs']):
        start=bank.follow[2*j]
        a,b=[s[t-style.BASE]for t in (start,start+1)]
        compare(a,b)
        orig=cache.locate(start)[1]+style.RAW
        compare(a,s[orig])
        assert cache.locate(start)==cache.locate(start+1)
        assert np.array_equal(bank.priority[start],bank.priority[start+1])
        mask=bank.priority[start]<=1
        assert mask.sum()==6 and not np.array_equal(a['action'][mask],b['action'][mask])
        assert not mask[r['steps']:].any()
        assert hashlib.sha256((BANK/(r['name']+'.npz')).read_bytes()).hexdigest()==r['sha256']
    sampled=[int(bank.index(n))for n in range(32000)]
    bank.start=500*32
    assert [int(bank.index(i))for i in range(64)]==sampled[16000:16064]
    count=sum(i>=bank.follow[0]for i in sampled)
    res=dict(inputs=len(doc['pairs']),checked=len(bank.follow),hits=count,unique=len(set(sampled)&set(bank.follow)),draws=len(sampled),resume=64)
    assert 350<count<1050
    (H/'mix-pass154.json').write_text(json.dumps(res));print('OK',res)
if __name__=='__main__':
    if sys.argv[1]=='check':
        stage=setup()
        from run152 import env,PY,B
        subprocess.run([PY,'-Bu',__file__,'verify'],env=dict(env(stage),CUDA_VISIBLE_DEVICES=''),cwd=B,check=True)
    else:verify()
