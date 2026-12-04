"""Stop only the active review worker/finisher before applying explicit label corrections."""
import json,os,signal,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
rows={}
for p in Path('/proc').glob('[0-9]*'):
    try:
        if p.stat().st_uid!=os.getuid():continue
        st=(p/'stat').read_text().rsplit(')',1)[1].split()
        if st[0]=='Z':continue
        cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        rows[int(p.name)]=dict(ppid=int(st[1]),cmd=cmd)
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
roots={pid for pid,r in rows.items() if str(B) in r['cmd'] and
    ('/ops/finish_quality_review_1204.py' in r['cmd'] or ('/data/robotwin50_annotate.py' in r['cmd'] and '--review-existing' in r['cmd']))}
desc=set(roots)
for _ in range(15):desc|={pid for pid,r in rows.items() if r['ppid'] in desc}
assert os.getpid() not in desc
for pid in roots:
    try:os.kill(pid,signal.SIGSTOP)
    except ProcessLookupError:pass
for pid in desc-roots:
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
for pid in roots:
    try:os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    except ProcessLookupError:pass
time.sleep(2)
print(json.dumps(dict(roots=sorted(roots),stopped=sorted(desc),purpose='apply reviewed contact corrections; restart the existing finisher afterwards')))
