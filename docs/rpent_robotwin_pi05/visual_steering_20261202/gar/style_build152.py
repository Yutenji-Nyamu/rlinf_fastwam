"""Derive the style job only from the verified warm start. Separate paths for probes and official training."""
from pathlib import Path
import json,hashlib,os,sys
M=Path(__file__).resolve().parent
G=M.parent
D=G/'train152'
def once(src,x,y):
    assert src.count(x)==1,x
    return src.replace(x,y)
def stage():
    old=G/'train149b'
    checks=json.loads((M/'ready149.json').read_bytes())['b']['files']
    D.mkdir(exist_ok=True)
    for name,sha in checks.items():
        f=old/name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
        s=f.read_text()
        if f.suffix=='.py':
            s=s.replace('gar149b-one','gar152-one').replace('probe149b','probe152').replace('One149b','One152')
        if name=='train142.py':
            s=once(s,'from retry_data148 import configure','from style_data152 import configure')
            s=once(s,'starts=20080,','old_starts=20080,style_key=cfg.actor.dataset152,speed=cfg.actor.speed152,')
            s=once(s,"r['raw']>0 and r['recovery']>r['added']>0","r['styles']>0 and r['recovery']>0")
            s=once(s,"if mode=='check':","if mode=='check':")
            s=once(s,'    probe=mode==\'probe\'',"    probe=mode in ('probe','fill')")
            s=once(s,'        cfg.runner.max_steps=12',"""        cfg.runner.max_steps=12""")
            s=once(s,"    return root/name,configure(cfg,HERE.parent/'review146')","""    cfg=configure(cfg,HERE.parent/'review146')
    if mode=='fill':
        cfg.runner.max_steps=math.ceil((13460+cfg.actor.new152)/32)
        cfg.actor.speed152='original'
    return root/name,cfg""")
            s=once(s,"('check','probe','run')","('check','probe','fill','run')")
            s=once(s,"    else:\n        assert READ(job/'retention118.json')","    elif mode=='fill':\n        print('warmed',job,flush=True)\n    else:\n        assert READ(job/'retention118.json')")
        if name=='train142_check.py':
            s=once(s,'from retry_data148 import loader,metadata,N','from retry_data148 import N\nfrom style_data152 import loader,metadata')
            s=once(s,'==RAW+REC','==RAW+REC+RAW+cfg.actor.new152')
        if name=='train142_worker.py':
            s=once(s,'from retry_data148 import loader,metadata','from style_data152 import loader,metadata')
            s=once(s,'from train142_cache import open_mixed','from style_cache152 import open_mixed')
            s=once(s,'dict(raw=0,recovery=0,added=0','dict(styles=0,raw=0,recovery=0,added=0')
            s=once(s,'        self.priority=metadata(self.cfg).priority',"""        from style_data152 import channel_index,record_channels
        meta=metadata(self.cfg)
        self.priority=meta.priority
        self.channels152=channel_index(meta)
        self.record152=record_channels""")
            start=s.index('        count=int((torch.as_tensor(keys)<RAW)')
            end=s.index('        return super().get_train_model_output',start)
            s=s[:start]+"        self.record152(self.stats142,self.channels152,keys)\n"+s[end:]
            s=once(s,'            open_mixed(self)',"""            open_mixed(self)
            from perf152 import collect,optimize
            optimize(self)
            if self.cfg.runner.max_steps==12:collect(self)""")
        if f.suffix=='.py':compile(s,name,'exec')
        (D/name).write_text(s)
    for name in ('style_data152.py','style_cache152.py','perf152.py'):
        (D/name).write_bytes((M/name).read_bytes())
    print('style152 staged',flush=True)
if __name__=='__main__':stage()
