import re,os,time,sys,json,io,zipfile,fcntl,hashlib
from pathlib import Path
p=here=Path(__file__).resolve().parent
lock=(p/'packing180.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
from paired_runs_archive import encode
read=lambda f:json.loads(f.read_bytes())
dst=Path('/data2')/Path.home().name/'gar180-eval'
dst.mkdir(exist_ok=True)
assert dst.resolve()==dst and dst.stat().st_uid==os.getuid()
H=p.parent.parent/'handoff174'
sel=H/'style-selection159'
note=p/'packed180.json'
base={'profiles':['GAR174-one']}
record=read(note) if note.exists() else dict(rows={},task='put_object_cabinet',version='evaluation/gar174-dec26',limit=700,horizon=100,denoise=1,profiles=base['profiles'])
def save():
 t=note.with_suffix('.tmp');t.write_text(json.dumps(record,indent=1));t.replace(note)
def digest(f):
 h=hashlib.sha256()
 with f.open('rb')as i:
  for b in iter(lambda:i.read(4<<20),b''):h.update(b)
 return h.hexdigest()
allowed={'chunks.jsonl','executed142.npz','final.png','group141.json','initial.json','initial.png','reaction.jsonl','result.json','review142.json','review142.mp4','scorer.npz','terminal142.npz'}
def push(z,f,n):
 assert f.is_file() and not f.is_symlink()
 b=f.read_bytes()
 if f.suffix=='.json':b=encode(json.loads(b))
 elif f.suffix=='.jsonl':b=b''.join(encode(json.loads(s))for s in b.splitlines())
 elif f.suffix=='.npz':
  with zipfile.ZipFile(io.BytesIO(b)) as zi:
   for k in zi.namelist():
    assert re.fullmatch('[a-zA-Z0-9_]+[.]npy',k)
    with zi.open(k) as a:assert re.search(b"'descr': '[|<>][fiub][0-9]+'",a.read(128)),k
 elif f.suffix=='.npy':assert re.search(b"'descr': '[|<>][fiub][0-9]+'",b[:128])
 elif f.suffix=='.png':assert b.startswith(b'\x89PNG')
 else:assert f.name=='review142.mp4' and b[4:8]==b'ftyp'
 i=zipfile.ZipInfo(n,(2026,12,26,0,0,0))
 i.compress_type=zipfile.ZIP_DEFLATED if f.suffix in ('.json','.jsonl') else zipfile.ZIP_STORED
 z.writestr(i,b)

allgroups=[]
for src in read(sel/'matrix175.json')['records']:
    folder=sel/'rollouts'/src['label']/'formal/A'
    assert folder.resolve().is_relative_to(sel) and folder.resolve()==folder
    r=read(folder/'verified.json')
    assert r['n']==src['n']==192 and r['success']==src['success'] and not r['agent_errors']
    style=src['style']
    step=int(src['label'].split('-')[4])
    channel=int(src['label'].split('-')[0][5:])
    key=f"gar174-{step}-{style}-{src['cfg']:g}"
    row={k:r[k]for k in ['n','success','calls','agent_errors','failed']}
    row.update(step=step,channel=channel,cfg=src['cfg'],style=style,degraded=r['reaction']['degraded'])
    allgroups.append((key+'.zip',folder,row))
assert len(set(x[0] for x in allgroups))==len(allgroups)==12
priority=['gar174-90000-'+k+'-1.zip'for k in ('fast','normal','careful','lift_high')]
assert set(priority)<={a[0] for a in allgroups}
allgroups.sort(key=lambda a:priority.index(a[0]) if a[0]in priority else 5)
seeds=None
for zname,root,row in allgroups:
 target=dst/zname
 if zname in record['rows']:
  assert target.stat().st_size==record['rows'][zname]['bytes']
  continue
 r=read(root/'verified.json')
 assert r['n']==192
 order=sorted(root.glob('seed-*'),key=lambda x:int(x.name[5:]))
 current=[int(x.name[5:])for x in order]
 if seeds==None:seeds=current
 assert len(set(current))==192 and current==seeds
 actions=calls=won=rgb=0
 with zipfile.ZipFile(dst/'writing.zip','w',allowZip64=True) as z:
  z.writestr('group.json',json.dumps(row,indent=1))
  for f in sorted(root.glob('batches-g*.jsonl')):push(z,f,'formal/A/'+f.name)
  push(z,root/'verified.json','formal/A/verified.json')
  for case in order:
   assert case.resolve()==case
   info=read(case/'result.json');v=read(case/'review142.json');ini=read(case/'initial.json')
   assert v['steps']==info['steps'] and v['video_bytes']==(case/'review142.mp4').stat().st_size and v['seed']==info['seed']==int(case.name[5:])
   assert ini['denoising_steps']==1 and ini['limit']==700 and ini['horizon']==100
   assert len(list(case.glob('input-*.npz')))==info['calls']
   assert allowed-{'reaction.jsonl'}<={f.name for f in case.iterdir()}
   assert (case/'reaction.jsonl').is_file()==('reactive-' in root.parents[1].name)
   actions+=info['steps'];calls+=info['calls'];won+=info['native_success'];rgb+=len(v['actual_rgb_steps'])
   for f in sorted(case.iterdir()):
    assert f.name in allowed or re.fullmatch(r'(input-\d{4}\.npz|proposal-\d{4}\.npy|candidate-\d{4}-\d+\.npy)',f.name),f.name
    push(z,f,'formal/A/'+case.name+'/'+f.name)
  count=len(z.namelist())
 assert won==r['success']==row['success']
 os.replace(dst/'writing.zip',target)
 record['rows'][zname]=dict(n=192,success=won,actions=actions,calls=calls,real_rgb_times=rgb,files=count,bytes=target.stat().st_size,sha256=digest(target),degraded=row['degraded'])
 save()
 print('packed',time.ctime(),zname,target.stat().st_size,flush=True)
assert len(record['rows'])==12
name='gar174-follow-cfg.zip'
with zipfile.ZipFile(dst/'follow-writing.zip','w') as z:
 for prefix,total,n in [('gar174-one-global_step_'+str(step)+'-follow',930,163) for step in [90000,84500,100000]]+[('cfg175',612,102)]:
    f=H/(prefix+'.json')
    meta=read(f)
    if prefix=='cfg175':assert meta['count']==n and meta['outputs']==total
    else:assert meta['probes']==total and meta['groups']==n
    push(z,f,f.name)
    with zipfile.ZipFile(f.with_suffix('.npz')) as nums:
        assert len(nums.namelist())==total
        for key in nums.namelist():
            assert re.fullmatch(r'[0-9]+-[a-z_0-9.-]+\.npy',key),key
            assert re.search(b"'descr': '[|<>][f][0-9]+'",nums.read(key)[:100])
    z.write(f.with_suffix('.npz'),f.with_suffix('.npz').name)
os.replace(dst/'follow-writing.zip',dst/name)
record['follow']={'name':name,'bytes':(dst/name).stat().st_size,'sha256':digest(dst/name),'groups_per_checkpoint':163,'outputs':2790,'cfg_outputs':612,'cfg_cases':102}
(dst/'groups.json').write_text(json.dumps(record,indent=1))
(dst/'README.md').write_text("""# GAR 174 · 100-step actions · 90k milestone

12 groups of 192 RoboTwin put_object_cabinet rollouts each. The 90k checkpoint scored 749/768 across normal, fast, careful and lift_high with CFG 1. Fast reached 189/192, median 222 steps on success. 84.5k and 100k scored 745 and 740 respectively. Reactive evaluation uses one denoising step, up to 100 actions per proposal and a limit of 700 steps. All results used 16 rows for numerical agreement. See groups.json for group details and hashes. The inference expert is under experts/put_object_cabinet/gar174-h100-90000 in yutenjiNyamu/SidneyXie-pi05_robotwin-backup. The training pool is gar/166. Some seeds overlap training examples.

Each rollout is in formal/A/seed-*/. review142.mp4 uses decision-time RGB plus the terminal frame with a per-step trajectory trace. See review142.json for original RGB timestamps. executed142.npz includes per-step controls and physical states. input-*.npz stores policy inputs. Other files include scorer, initial and final images, action proposals, chunk and reaction logs as available.

gar174-follow-cfg.zip contains 3 checkpoints x (93 near + 70 far) matched groups with 930 raw action proposals per model plus 612 raw proposals from the 102-case style and numerical constraint probe on 84.5k. JSON metadata provides target and outside-target response, variants, and error summaries. These conditional response tests are separate from 2304 closed-loop episodes.

[Code and documentation](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar174-h100-90k-complete-20261226)
""")
record['done']=True;save();print('finished 2304',flush=True)
