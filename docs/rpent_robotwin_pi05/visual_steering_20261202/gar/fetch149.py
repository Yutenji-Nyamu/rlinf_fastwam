"""Inflate the lightweight 149 release into a complete local dataset. Python 3.10+."""
from pathlib import Path
import argparse,hashlib,os,re,shutil,subprocess,sys,time,urllib.request,tempfile
ROOT=Path(__file__).resolve().parent
SERVER='https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/'
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as handle:
        for part in iter(lambda:handle.read(4<<20),b''):h.update(part)
    return h.hexdigest()
def fetch(old):
    n=0
    for row in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,key=row.split('  ',1)
        if not key.endswith('.parquet'):continue
        assert re.fullmatch('[a-z0-9]+/data/chunk-[0-9]+/episode_[0-9]+[.]parquet',key)
        path=ROOT/key
        assert path.resolve().is_relative_to(ROOT)
        n+=1
        if path.exists():
            if sha(path)!=digest:raise ValueError(f'Existing file does not match: {path}')
            continue
        path.parent.mkdir(exist_ok=True,parents=True)
        if old and (old/key).is_file():
            src=(old/key).resolve()
            if sha(src)!=digest:raise ValueError(key)
            try:os.link(src,path)
            except OSError:shutil.copyfile(src,path)
            continue
        for attempt in range(4):
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False)as part:
                    tmp=Path(part.name)
                    with urllib.request.urlopen(SERVER+key,timeout=180)as response:
                        shutil.copyfileobj(response,part,4<<20)
                if sha(tmp)!=digest:raise ValueError(key)
                tmp.replace(path)
                break
            except (OSError,ValueError):
                if tmp:tmp.unlink(missing_ok=True)
                if attempt==3:raise
                time.sleep(3**attempt)
        print(n,'/ 108',key,flush=True)
    assert n==108
    subprocess.run([sys.executable,'-Bu',ROOT/'restore149.py'],check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing',type=Path,help='Existing 108 dataset root')
    fetch(parser.parse_args().existing)
