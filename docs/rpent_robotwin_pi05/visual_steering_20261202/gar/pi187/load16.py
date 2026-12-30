"""Read CPU use and wait counters of these 16 active replay workers only."""
from stage16 import U,R,load,Path,json,time,statistics
import os,collections
BASE=U/'lanes16parts'
def pod(pid):
    p=Path('/proc',str(pid))
    if not(p.is_dir()and p.stat().st_uid==os.getuid()):return None
    if b'speedcheck187.py' not in (p/'cmdline').read_bytes():return None
    a=(p/'stat').read_text().split()
    io=dict(i.split(': ')for i in (p/'io').read_text().splitlines())
    return dict(tick=sum(int(i)for i in a[13:15]),cpu=a[2],wait=(p/'wchan').read_text().strip(),
        read=int(io['read_bytes']),logical=int(io['rchar']),n=int(a[19]),rss=int(a[23])/256.)
def measure():
    rows=[]
    ref=load(BASE/'status.json')['start']
    targets={i:int((BASE/f'group{i}.pid').read_text()) for i in range(16)}
    for _ in range(90):
        live={}
        for i,p in targets.items():
            try:
                val=pod(p)
                if val:live[i]=val
            except (FileNotFoundError,ProcessLookupError,IndexError,PermissionError):continue
        if not live:break
        rows.append(dict(t=round(time.time()-ref,2),active=live,frames=len(list(BASE.glob('*-pi/frame-000.json')))))
        (R/'cpu16-local.json').write_text(json.dumps(rows))
        time.sleep(3)
def digest():
    rows=load(R/'cpu16-local.json')
    out=[]
    for first,end in [(0,1),(1,16),(16,24),(24,25)]:
        old=[r for r in rows if first<=r['frames']<end]
        if len(old)<2:continue
        dt=old[-1]['t']-old[0]['t']
        common=[k for k in old[0]['active'] if k in old[-1]['active']]
        def diff(k):return sum(old[-1]['active'][i][k]-old[0]['active'][i][k] for i in common)
        if not common or dt<=0:continue
        out.append(dict(n=len(common),numframes=[first,end-1],interval=[old[0]['t'],old[-1]['t']],core_per_worker=round(diff('tick')/os.sysconf('SC_CLK_TCK')/dt/len(common),2),
          physical_read_MiB=round(diff('read')/2**20,2),logical_MiB=round(diff('logical')/2**20,2),
          states=dict(collections.Counter(x['cpu']for r in old for x in r['active'].values())),
          waits=dict(collections.Counter(x['wait']for r in old for x in r['active'].values()))))
    return out
if __name__=='__main__':measure()
