"""Measure resolved training files, mapped devices, segment cache progress and allocated space."""
from pathlib import Path
from collections import Counter
import time,os,json,shutil,re
R=Path(__file__).resolve().parent;G=R.parents[1];T=G/'handoff182/pi187'
D=G/'main187-joint-64-12';J=T/'joint185';L=Path.home()/'gar183/pool187/full'
job=Path('/data')/Path.home().name/'models/cabinet-clean-192/gar187-five'
read=lambda p:json.loads(p.read_bytes())
mounts={Path(k).stat().st_dev:k.strip('/')for k in ['/data','/home','/data2']}
def footprint():
    out={};seen=set();counts=Counter();sizes=Counter()
    def file(a,k):
        p=a.resolve(strict=True)
        s=p.stat();dev=mounts.get(s.st_dev,'foreign')
        if (s.st_dev,s.st_ino)in seen:return
        seen.add((s.st_dev,s.st_ino))
        counts[k+'_'+dev]+=1;sizes[k+'_'+dev]+=s.st_blocks*512
    rows=read(J/'dense158/manifest159.json')
    for j,r in enumerate(rows):
        p=Path(r['folder'])
        for n in ((['offsets.npy','rgb.zst'] if r['source']=='replayed'else ['rgb.npy'])+['q.npy']+(['execution.npz'] if j>=2799-108 else [])):file(p/n,'episodes')
    mix=read(D/'mix143.json')['all']
    bases={Path(r['root']).resolve(strict=True)for r in mix}
    for folder in bases:
        for f in folder.rglob('*'):
            if f.is_file():file(f,'base')
    out['base_devices']=dict(Counter(mounts.get(k.stat().st_dev,'foreign')for k in bases))
    for f in (J/'bank148').glob('*.npz'):file(f,'bank')
    for f in L.glob('keys-*.safetensors'):file(f,'features')
    for f in list(J.glob('*.npy'))+list(J.glob('active/*/*.npy'))+list(D.glob('*.npy')):file(f,'index')
    out.update(base_rows=len(mix),rows=len(rows),counts=counts,allocated_gib={k:round(v/2**30,4)for k,v in sizes.items()})
    checkpoint=job.parent/'gar185-five/checkpoints/global_step_21000'
    out['ref_wts']=(checkpoint/'actor/model_state_dict/full_weights.pt').stat().st_size
    out['ref_full']=sum(f.stat().st_size for f in checkpoint.rglob('*')if f.is_file())
    out['cache_gib']=[read(J/f'active/64-{n}/map.json')['gib']for n in range(30)]
    return out
def sample():
    fg=read(R.parent/'five182/foreground.json')
    now={'at':time.strftime('%F %T'),'phase':fg.get('phase'),'part':fg.get('part'),'owner':fg['pid']}
    if now['part']!=None:
        lease=read(J/f"active/64-{now['part']}/lease.json")
        if lease['pid']==fg['pid'] and Path(lease['index'][0]).exists():
            now.update(ready=Path(lease['index'][0]).read_bytes()[::33].count(1),total=lease['slots'])
    measured={}
    for d in Path('/proc').glob('[0-9]*'):
        try:
            if d.stat().st_uid!=os.getuid():continue
            cmd=(d/'cmdline').read_bytes()[:170]
            if b'One152'not in cmd and b'One187'not in cmd and b'train142'not in cmd and b'One159'not in cmd:continue
            ds=set();fd=list((d/'fd').iterdir())
            for h in fd:
                try:ds.add(os.readlink(h))
                except OSError:pass
            ds.update(line.split(None,5)[-1] for line in (d/'maps').read_text().splitlines()if '/'in line)
            dev=Counter(k for s in ds for k in (*(f'/{d}/' for d in mounts.values()),'/memfd:gar159','/dev/shm') if s.startswith(k))
            dev['teacher_maps']=sum('keys-' in s and '.safetensors'in s for s in ds)
            dev['rgb']=sum('rgb.npy'in s or 'rgb.zst'in s for s in ds)
            dev['majflt']=int((d/'stat').read_text().rsplit(') ',1)[1].split()[9])
            measured[d.name]=dev
        except OSError:pass
    now['measured']=measured
    now['available_gib']={p:round(shutil.disk_usage('/'+p).free/2**30,2)for p in mounts.values()}
    now['host_avail_gib']=round(int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20,1)
    return now
if __name__=='__main__':print(json.dumps(dict(files=footprint(),live=sample())))