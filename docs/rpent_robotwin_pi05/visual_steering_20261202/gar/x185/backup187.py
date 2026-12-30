"""Protect the reproducible 50k run outside its active filesystem."""
import hashlib, os, json, shutil, zipfile
from pathlib import Path
B=Path(__file__).resolve().parent
L=B.parent
H=L.parent.parent/'handoff182'
P=H/'poolplus186/full/x186'
prot=Path('/data')/Path.home().name/'models/protected-eval/gar-x186-50k-20261230'
dst=Path('/data2')/Path.home().name/'gar-x186-protected-20261230'
def sha(x):
    with x.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def main():
    dst.mkdir(mode=0o700,exist_ok=True)
    assert dst.resolve()==dst and dst.stat().st_dev!=prot.stat().st_dev
    manifest=json.loads((prot/'manifest187.json').read_bytes())
    assert shutil.disk_usage(dst).free>sum(x['bytes']for x in manifest.values())+10*2**30
    for name,line in manifest.items():
        assert Path(name).name==name
        res=dst/name
        if not res.exists():
            tmp=res.with_suffix('.part')
            assert not tmp.is_symlink()
            shutil.copyfile(prot/name,tmp)
            assert sha(tmp)==line['sha256']
            os.replace(tmp,res)
        assert sha(res)==line['sha256'] and not res.is_symlink()
        print(name,line['bytes'],flush=True)
    arch=dst/'recipe187.zip'
    with zipfile.ZipFile(arch,'w',zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for src in sorted(L.glob('*.py'))+sorted((L.parent/'five182').glob('*.py')):
            z.write(src,src.parent.name+'/'+src.name)
        for src in [*sorted((P/'eval/step-050000/scores').glob('core-*.json')),*sorted((P/'eval/step-050000/follow').glob('*.json'))]:
            z.write(src,src.parent.name+'/'+src.name)
        z.write(prot/'manifest187.json','manifest187.json')
    with zipfile.ZipFile(arch)as z:assert z.testzip()is None
    manifest[arch.name]={'bytes':arch.stat().st_size,'sha256':sha(arch)}
    for target in [dst/'independent.json', B/'independent.json']:
        target.write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
