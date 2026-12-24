"""Switch the next same-seed capture children. Keep the parent process, queue and remaining order intact."""
import os,time,sys,hashlib
from switch155 import M,G,B,read,write
from pilot164 import H,SOURCES,owner,load
import arm159
def main():
    owner()
    done=read(H/'tested.json')
    for key,card in done['tests']:
        metrics=read(H/(key+'.json'))
        assert metrics['card']==card and metrics['saved']>180 and metrics['breaks']==0
        assert metrics['old_pixels'] and metrics['matched']>=14
    f=M/'queue159.json';b=read(f);old=arm159.payload()
    assert old==b['source'] and b['status']=='armed'
    changes={k:load(k)for k in SOURCES}
    assert not (H/'applied.json').exists()
    print('passed',done['tests'],flush=True)
    if sys.argv[1]!='start':return
    write(H/'original.json',b)
    for name in changes:
        original=M/name
        assert original.resolve()==original
        (H/(name+'.orig')).write_bytes(original.read_bytes())
    try:
        owner()
        for name,value in changes.items():write(M/name,value)
        new=arm159.payload()
        assert {k for k in new if new[k]!=old[k]}=={str((M/k).relative_to(G))for k in changes}
        sources={k:hashlib.sha256((M/k).read_bytes()).hexdigest() for k in ('prefix164.py','native164.py')}
        write(f,dict(b,source=new,camera_helpers164=sources))
        assert read(f)['source']==arm159.payload()
        write(H/'applied.json',dict(time=time.time(),helpers=sources,changes={k:new[k]for k in new if old[k]!=new[k]}))
        print('enabled',read(H/'applied.json'),flush=True)
    except BaseException:
        for name in changes:write(M/name,(H/(name+'.orig')).read_text())
        write(f,b)
        raise
if __name__=='__main__':main()
