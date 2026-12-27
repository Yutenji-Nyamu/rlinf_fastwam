"""Archive only verified extra drawer-order episodes. Exclude logs, user paths and other experiments."""
from pathlib import Path
import fcntl,os,hashlib,json,re,time,sys,io,zipfile,shutil
A=Path(__file__).resolve().parent
F=A.parent/'round181order'
W=F/'frames'
def read(p):return json.loads(p.read_bytes())
def checksum(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def save(f,r):
    tmp=f.with_suffix('.part');tmp.write_text(json.dumps(r,indent=1,ensure_ascii=False)+'\n');tmp.replace(f)
def pack(folder):
    folder.mkdir(exist_ok=True,parents=True)
    rows=read(W/'manifest181.json')
    assert read(W/'order181_audit.json')['valid']and read(F/'next.json')['checked_order_starts']==20323
    assert len(rows)==78 and sum(r['n']for r in rows)==20323
    assert len(set(r['key']for r in rows))==78 and len(set(r['seed']for r in rows))==34
    assert not re.search(r'(?i)/home/|/data2?/|://|password|secret|token',json.dumps(rows))
    files={}
    for i in range(0,len(rows),8):
        file=folder/f'order182-{i//8:02}.zip'
        items=rows[i:i+8];total=0
        for r in items:
            assert re.fullmatch('[0-9]+-(?:OGLP|GLOP|TOGETHER)(?:_[0-9]+)?',r['key'])
            assert r['success']and r['stable']and r['world_error']<1e-5
            total+=r['n']
        if not file.exists():
            tmp=file.with_suffix('.part')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1)as zf:
                zf.writestr('episodes.json',json.dumps(items,indent=1))
                for r in items:
                    path=W/r['key']
                    assert checksum(path/'rgb.npy')==r['sha256']
                    for name in ('q.npy','execution.npz','rgb.npy','pass.json'):
                        if name.endswith('.json'):
                            assert not re.search(r'(?i)/home/|/data2?/|://|password|secret|token',(path/name).read_text())
                        if name.endswith('.npz'):
                            with zipfile.ZipFile(path/name)as z:
                                assert not any(b'/home/'in z.read(k) or b'/data/'in z.read(k) for k in z.namelist())
                        zf.write(path/name,r['key']+'/'+name)
            tmp.replace(file)
        with zipfile.ZipFile(file)as zf:
            assert json.loads(zf.read('episodes.json'))==items and zf.testzip()is None
        files[file.name]=dict(starts=total,episodes=len(items),sha256=checksum(file),bytes=file.stat().st_size)
        print(time.strftime('%T'),file.name,files[file.name],flush=True)
    save(folder/'order182.json',dict(episodes=78,scenes=34,starts=20323,files=files,items=rows))
    (folder/'README.md').write_text("""# GAR 182 · 78 extra drawer order demonstrations

These are native RoboTwin teacher rollouts. They were derived from 34 drawer demonstration scenes. 34 open the drawer first (OGLP), 34 lift first (GLOP) and 10 coordinate the two motions (TOGETHER). All passed the task criterion and remained successful 200 simulation substeps later.

The 10 independent ZIP files each contain episodes.json and one folder per demonstration. The joint trajectory q.npy contains the initial state plus one state per action. RGB images are stored before each action in rgb.npy, shape [T, 3, 240, 320, 3] in head, left wrist and right wrist order. execution.npz contains the commands and recorded scene state. pass.json gives the replay checks. order182.json contains all 78 descriptions, 20,323 valid starts and checksums. Event times count completed control steps. Some semantic intervals extend past the first success. Use the actual stop in the manifest to mask any such tail.

Combine this addition once with the preceding 498 episodes and both recovery supplements (9 and 19) to obtain the 604-episode drawer pool. Its seeds overlap the historical drawer benchmark.
""")
    return list(files)+['order182.json','README.md']
if __name__=='__main__':
    os.nice(8)
    with (A/'archive.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pack(Path(sys.argv[1]))
