"""Verify all GAR 185 incremental files, or write a portable dense manifest into a new directory.

python delta185_restore.py /path/to/gar/185-recovery
python delta185_restore.py /path/to/gar/185-recovery --base /path/to/joint/dense158/manifest159.json --out /path/to/fresh-185
The original 108 drawer parquet episodes remain registered by the base pool.
"""
import argparse, hashlib, json, zipfile
from collections import Counter
from pathlib import Path
INDEX='a1e7eff7300eda719a4af5f8e26d799e02c3effc77b1026ed746e388ffc4f737'
def check(value,name):
    if not value:raise ValueError(name)
def verify(f,digest,output=None):
    h=hashlib.sha256()
    for buf in iter(lambda:f.read(4<<20),b''):
        h.update(buf)
        if output is not None:output.write(buf)
    check(h.hexdigest()==digest,getattr(f,'name','hash mismatch'))
def restore(root,base=None,out=None):
    index=root/'delta185.json'
    with index.open('rb')as f:verify(f,INDEX)
    meta=json.loads(index.read_bytes())
    rows=meta['items']
    prefix=json.loads(base.read_bytes()) if base else []
    if base:
        check(len(prefix)==2605 and len({r['key'] for r in prefix+rows})==2691,'base manifest')
        check(all(Path(r['folder']).is_absolute() for r in prefix),'base must resolve its own episode paths first')
    for name,row in meta['files'].items():
        path=root/name
        check(path.stat().st_size==row['bytes'],name)
        with path.open('rb')as f:verify(f,row['sha256'])
    if out:out.mkdir(parents=True,exist_ok=False)
    table={r['key']:r for r in rows}
    seen=[]
    for name,row in meta['files'].items():
        if not name.endswith('.zip'):continue
        with zipfile.ZipFile(root/name) as z:
            check(len(z.namelist())==6*len(row['keys']),name)
            for key in row['keys']:
                ep=table[key]
                check(json.loads(z.read(key+'/pass.json'))==ep,key)
                check(ep['folder']==key and ep['starts']==list(range(ep['cut'],ep['n'])),key)
                if out:
                    folder=out/'frames'/key
                    folder.mkdir(parents=True)
                    ep['folder']=str(folder)
                    (folder/'pass.json').write_text(json.dumps(ep,ensure_ascii=False),encoding='utf-8')
                for file,sha in meta['file_sha256'][key].items():
                    with z.open(key+'/'+file) as data:
                        if out:
                            with (folder/file).open('xb') as w:verify(data,sha,w)
                        else:verify(data,sha)
                seen.append(key)
    check(seen==list(table),'row order')
    check(sum(len(r['starts'])for r in rows)==18001,'starts')
    check(sum(r['n'] for r in rows)==22037,'frames')
    check(Counter(r['task']for r in rows)==meta['by_task'],'task counts')
    if out:
        (out/'dense158').mkdir()
        (out/'dense158/manifest159.json').write_text(json.dumps(prefix+rows,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(verified=12,added=len(rows),images=66111,starts=18001,
        dense_written=len(prefix+rows) if out else 0)))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    if bool(args.base)!=bool(args.out):cli.error('pair --base and --out or omit both')
    restore(args.root,args.base,args.out.resolve() if args.out else None)
