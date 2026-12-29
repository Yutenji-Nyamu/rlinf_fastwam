"""One CPU comparison across the 4th and 5th 185 leases, never modifies the queue."""
import json,os,sys,time
from pathlib import Path
from masked185 import second,read

def watch(gar,owner):
    hand=gar/'handoff182'
    root=hand/'joint185'
    p=hand/'pi185'
    source=p/'masked185-4.json'
    final=p/'masked185-5.json'
    stop=time.monotonic()+4*3600
    assert not final.exists() and len(read(source)['data'])==128
    while time.monotonic()<stop and Path('/proc',str(owner)).exists():
        stamp=gar/'review146/five182/foreground.json'
        if stamp.exists():
            try:
                f=read(stamp)
            except (ValueError,FileNotFoundError):
                f={}
            if f.get('name')=='pi185_train' and f.get('pid')==owner:
                if f.get('part',-1)>4:
                    break
                if f.get('part')==4 and f.get('phase') in ('run','fill','train'):
                    lease=root/'active/64-4/lease.json'
                    if lease.exists():
                        state=read(lease)
                        if state['pid']==owner and state['part']==4:
                            name,dev,ino,n=state['index']
                            st=Path(name).stat()
                            if st.st_uid==os.getuid() and (dev,ino,n)==(st.st_dev,st.st_ino,st.st_size):
                                hot=Path(name).read_bytes()[::33]
                                if all(hot[z['target']]==1 for z in read(source)['data']):
                                    result=second(root,source)
                                    print(result,flush=True)
                                    tmp=final.with_suffix('.new')
                                    tmp.write_text(json.dumps(result))
                                    tmp.replace(final)
                                    return
        time.sleep(30)
    print('no matching lease',flush=True)

if __name__=='__main__':
    watch(Path(sys.argv[1]),int(sys.argv[2]))
