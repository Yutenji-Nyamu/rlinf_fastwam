import datetime, json, subprocess
from pathlib import Path
b = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
def read(p):
    try: return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError): return None
def tail(p, n=1200):
    if not p.exists(): return None
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-n));return f.read().decode(errors='replace')
slots = {}
for name in ['slot-06-1203','slot-07-1203']:
    r=b/name;result=read(r/'result.json')
    slots[name] = {k:read(r/(k+'.json')) for k in ['queued','ready','started','released']}
    slots[name]['jobs']=[{k:x.get(k) for k in ['name','ok']} for x in (result or {}).get('results',[])]
    slots[name]['arm_error']=tail(r/'repair-error.txt')
r=b/'results/recovery-1203-02'
sources=read(Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/source_manifest.json')) or {}
checkpoints=Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),
    checkpoint=max(read(p)['step'] for p in checkpoints.glob('global_step_*/dojo-complete.json')),
    slots=slots,recovery={k:read(r/(k+'.json')) for k in ['ready-for-teacher','receipt','error']},
    follow={s:read(b/f'results/marker-follow-{s}-1203/receipt.json') for s in ['left','right']},
    sources=len(sources.get('sources',{})),source_complete=sources.get('complete'),
    full_prepare=tail(Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/full-prepare.log'),500),
    grpo=tail(Path.home()/'deployment-20261127/bottle-score56/formal-driver.log',1100),
    recovery_export=tail(Path('/data2/chenyiteng/visual-steering-20261203/recovery-1203-02/export.log'),900),
    recovery_export_complete=Path('/data2/chenyiteng/visual-steering-20261203/recovery-1203-02/EXPORT_COMPLETE.json').is_file(),
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True))))
