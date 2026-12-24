"""Instrument the two existing per-seed camera programs, using only verified, identical RGB prefixes."""
from pathlib import Path
import hashlib,os,json,time,sys
from prefix164 import find,eligible
from plan158 import D,M,G,B,read,write,digest
import numpy as np

class Frames:
    def __init__(self,r,tape,trace):
        self.log=dict(key=r['key'],total=r['n'],saved=0,real=0,matched=0,render=0.,reuse=0.,tests=[],breaks=0)
        self.trace=trace
        self.length=0
        rows=read(D/'manifest159.json')
        n,other=find(r,tape,eligible(r,rows))
        if n<10:return
        root=D/other['key']
        receipt=read(root/'pass.json')
        if any(digest(root/f)!=receipt['sha'][f]for f in ('rgb.npy','q.npy','execution.npz')):return
        self.rgbs=np.load(root/'rgb.npy',mmap_mode='r')
        self.q=np.load(root/'q.npy')
        with np.load(root/'execution.npz')as z:self.world=z['physical']
        self.length=n
        self.log.update(source=other['key'],same_prefix=n)
    def take(self,i,out,q,phys,capture,env,sub,cam):
        start=time.monotonic()
        probe=os.environ.get('GAR_TWIN_PROBE164')=='1' and (i%16==3 and i<197)
        if i<self.length:
            if not np.array_equal(q[-1],self.q[i]) or (i and not np.array_equal(phys[-1],self.world[i-1])):
                self.length=0
                self.log['breaks']+=1
            elif i and i<self.length-1 and not probe:
                out[:]=self.rgbs[i]
                self.log['saved']+=1
                self.log['reuse']+=time.monotonic()-start
                return
        native=capture(env,sub,cam)
        assert np.array_equal(native['qpos_target14'],q[-1]) or np.allclose(native['qpos_target14'],q[-1],atol=1e-6)
        for k,v in enumerate(('head','left_wrist','right_wrist')):out[k]=native[v]
        elapsed=time.monotonic()-start
        self.log['real']+=1
        self.log['render']+=elapsed
        if i<self.length:
            if np.array_equal(out,self.rgbs[i]):self.log['matched']+=1
            else:
                if self.log['saved']:raise ValueError('prefix pixel discrepancy')
                self.log['breaks']+=1
                self.length=0
        if probe:
            begin=time.monotonic()
            sub.task._update_render()
            camera=env._get_camera(sub,'head')
            camera.take_picture()
            head=(camera.get_picture('Color')[:,:,:3]*255).clip(0,255).astype('uint8')
            sec=time.monotonic()-begin
            assert np.array_equal(out[0],head)
            self.log['tests'].append(dict(i=i,native=elapsed,head=sec,profile=self.trace['observations'][-1]))
    def finish(self,report):
        assert self.log['real']+self.log['saved']==report['n']
        self.log.update(wall=report['seconds'],setup=report['setup'],card=int(os.environ['CUDA_VISIBLE_DEVICES']),
                        old_pixels=report['old_pixels'],time=time.time())
        write(G/'handoff164'/(self.log['key']+'.json'),self.log)
        print('camera164',self.log['key'],self.log['saved'],self.log['real'],self.log['matched'],flush=True)

def updated(s):
    old="wrap(vector_env.class_decorator,dict(construction={},observations=[]),first)"
    assert s.count(old)==1
    s=s.replace('        start=time.time()\n        with patch.object','        from native164 import Frames\n        start=time.time()\n        trace=dict(construction={},observations=[])\n        frames=Frames(r,cmds,trace)\n        with patch.object',1)
    s=s.replace(old,'wrap(vector_env.class_decorator,trace,first)')
    a=s.index('            frame=capture_before(env,sub,cam)')
    b=s.index('            if i==0:',a)
    s=s[:a]+"            frames.take(i,rgb[i],q,phys,capture_before,env,sub,cam)\n"+s[b:]
    s=s.replace("        write(dest/'pass.json',report)","        frames.finish(report)\n        write(dest/'pass.json',report)")
    assert s.count('frames.finish')==s.count('frames=Frames')==1
    compile(s,'native164','exec')
    return s
