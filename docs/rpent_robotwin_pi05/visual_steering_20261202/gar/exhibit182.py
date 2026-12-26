"""Create a ZIP for offline comparison and verify every member against the manifest."""
import hashlib,json,sys,zipfile
from pathlib import Path

def digest(f):
    h=hashlib.sha256()
    for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()
def create(work,version=""):
    root=Path(work).resolve()
    assert version in ('','-200k')
    dest=root/('GAR-182-cases'+version+'.zip')
    docs={}
    items=[]
    for dirname,n,clips in [('182-order',9,12),('182-four',8,16)]:
        folder=root/dirname
        sources=sorted((folder/'source').glob('*.npz'))
        videos=sorted((folder/'video').glob('*.mp4'))
        assert len(sources)==n and len(videos)==clips
        items.extend(sources+videos)
        items.extend(sorted(folder.glob('*.html')))
        items.extend(sorted(folder.glob('*.py')))
        items.extend(sorted(folder.glob('*.json')))
        items.extend(sorted((folder/'source').glob('*.json')))
    temp=dest.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',allowZip64=True)as out:
        for file in items:
            k=file.relative_to(root).as_posix()
            assert file.resolve().is_relative_to(root) and k not in docs
            with file.open('rb')as h:docs[k]=dict(bytes=file.stat().st_size,sha256=digest(h))
            out.write(file,k)
        out.writestr('SHA256.json',json.dumps(docs,indent=1))
        out.writestr('README.txt','解压后打开 182-four/index.html 对照四个新任务，点抽屉三栏切到 182-order/index.html。\n每条轨迹的 NPZ 可用于重画标记。录像来自真实仿真执行的成功教师示范。\n')
    with zipfile.ZipFile(temp)as z:
        assert len(docs)+2==len(z.namelist())
        for k,v in docs.items():
            with z.open(k)as f:assert v['sha256']==digest(f)
        assert json.loads(z.read('SHA256.json'))==docs
    temp.replace(dest)
    with dest.open('rb')as f:print(dest.name,dest.stat().st_size,digest(f),len(docs))
if __name__=='__main__':create(*sys.argv[1:])
