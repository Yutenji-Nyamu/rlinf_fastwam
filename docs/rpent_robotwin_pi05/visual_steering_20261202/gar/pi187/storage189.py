import os,json,subprocess,time
from pathlib import Path
home=Path.home()
save=Path(__file__).with_name('storage189.json')
out={}
for path in [Path('/data')/home.name,home,Path('/data2')/home.name]:
    r=subprocess.run(['ionice','-c3','nice','-n','19','du','-x','-B1','--max-depth=4',str(path)],capture_output=True)
    rows=[]
    for line in r.stdout.decode(errors='replace').splitlines():
        n,p=line.split('\t',1)
        if int(n)>=2**28:rows.append([str(Path(p).relative_to(path)),round(int(n)/2**30,3)])
    out[str(path)]=dict(code=r.returncode,errors=r.stderr.count(b'\n'),rows=sorted(rows,key=lambda a:-a[1]))
    save.write_text(json.dumps(out));print(str(path),r.returncode,len(rows),flush=True)