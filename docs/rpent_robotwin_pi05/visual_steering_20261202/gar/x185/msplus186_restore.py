"""Verify the 20 ModelScope files. Optional restoration into a new directory only.

  python msplus186_restore.py gar/186-recovery
  python msplus186_restore.py gar/186-recovery --base joint185/dense158/manifest159.json --out fresh-186
  python msplus186_restore.py gar/186-recovery --base joint185/dense158/manifest159.json --xbase x186 --out fresh-186

The 108 parquet episodes are loaded separately as before. An existing 185-based X186
deck, if supplied, provides the original 824493 expanded rows and 617684 physical IDs.
"""
from pathlib import Path
import argparse,hashlib,io,json,zipfile,shutil
from collections import Counter
import numpy as np
INDEX='a3acb6469ad6b95956d8f061f7db071400d551e4355893dd93341629d97d385e'
README='48b275ff91766a0ab28f7d0d6562b733d64b2a9a3ec7f8ec07b7aa57594c7f0e'
EXPECTED={
 'lookup':'a677f827ce2f6accd1d94491b731a4ca3f12c6d4999743591301fb54c7d593ae',
 'actions':'0bd8a3c19a80a7858f55e776da5d7a7cd6210b692195853944e8b2d316931b10',
 'proprio':'465b9ee45d64809e2d7c8b51281625d781aefc7cc70cbdd3f1f8d19139c21777'}
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=1),encoding='utf-8')
def check(value,key):
    if not value:raise ValueError(key)
def verify_stream(f,expected,target=None):
    h=hashlib.sha256()
    while True:
        b=f.read(4<<20)
        if not b:break
        h.update(b)
        if target is not None:target.write(b)
    check(h.hexdigest()==expected,getattr(f,'name','hash mismatch'))
def verify(p,h):
    with p.open('rb')as f:verify_stream(f,h)
def restore(root,base=None,out=None,xbase=None):
    root=root.resolve()
    verify(root/'README.md',README)
    verify(root/'delta186.json',INDEX)
    meta=read(root/'delta186.json')
    rows=meta['items'];files=meta['files']
    check(len(files)==18 and len(rows)==124,'manifest dimensions')
    check(len(set(r['key']for r in rows))==len(set((r['t'],r['seed'])for r in rows))==124,'duplicate')
    check([r['key']for r in rows if r['t']==0 and r['seed']==53]==['xrecover186-0-53-smooth'],'drawer 53')
    check(sum(r['n']for r in rows)==29783 and sum(len(r['starts'])for r in rows)==22402,'sizes')
    check(Counter(r['t']for r in rows)=={0:13,1:25,2:27,3:30,4:29},'tasks')
    for name,entry in files.items():
        path=root/name
        check(path.stat().st_size==entry['bytes'],name)
        verify(path,entry['sha256'])
    table={r['key']:r for r in rows}
    admitted=read(root/'admitted.json')
    check([v['key']for v in admitted]==list(table),'order')
    holdout=read(root/'holdout.json')
    check(sum(len(v['after']) for v in holdout)==73,'held-out cases')
    used=set((r['t'],r['seed']) for r in rows)
    check(not any((z['task'],i) in used for z in holdout for i in z['after']),'overlap')
    counts=np.bincount(np.load(root/'draws256.npy'),minlength=846895)
    check(len(counts)==846895 and counts.sum()==7680000 and counts[824493:].sum()==184053,'draws')
    state=np.load(root/'state20.npy');act=np.load(root/'issued20.npy');lookup=np.load(root/'lookup-extra.npy')
    check(state.shape==act.shape==(22402,20) and lookup.shape==(22402,4),'labels')
    check(np.isfinite(state).all() and np.isfinite(act).all(),'nonfinite')
    if base:
        orig=read(base)
        check(len(orig)==2691 and len({v['key']for v in orig+rows})==2815,'185 dense manifest')
        check(all(Path(v['folder']).is_absolute()for v in orig),'resolve base paths before restoring')
    if out:
        out=out.resolve()
        out.mkdir(parents=True,exist_ok=False)
    paths=[]
    for name,group in files.items():
        if not name.endswith('.zip'):continue
        with zipfile.ZipFile(root/name)as z:
            expected=set()
            for k in group['keys']:
                r=table[k]
                check(r['folder']==k and r['starts']==list(range(r['cut'],r['n'])),k)
                check(json.loads(z.read(k+'/pass.json'))==r,k)
                digest=meta['file_sha256'][k]
                expected.add(k+'/pass.json')
                check(('plans.npz'in digest)==(r['control_space']=='ee_then_qpos'),k)
                if out:
                    folder=out/'frames'/k
                    folder.mkdir(parents=True)
                    r['folder']=str(folder)
                    write(folder/'pass.json',r)
                for file,sha in digest.items():
                    fn=k+'/'+file;expected.add(fn)
                    with z.open(fn)as src:
                        if out:
                            with (folder/file).open('xb')as target:verify_stream(src,sha,target)
                        else:verify_stream(src,sha)
                with np.load(io.BytesIO(z.read(k+'/execution.npz')))as v:
                    n=r['n'];cut=r['cut']
                    check(v['q'].shape==(n+1,14)and v['act'].shape==(n,14),k)
                    check(v['intrinsic'].shape==(3,3,3)and v['extrinsic'].shape==(n,3,3,4),k)
                    check(hashlib.sha256(v['act'][cut:].tobytes()).hexdigest()==r['suffix'],k)
                    check(np.array_equal(v['act'][cut:],v['suffix'][cut-len(v['ee']):]),k)
                paths.append(k)
            check(len(z.namelist())==len(expected) and set(z.namelist())==expected,name)
    check(paths==list(table),'zip order')
    offset=0
    for i,(r,a) in enumerate(zip(rows,admitted)):
        end=offset+a['starts']
        check(a['start']==824493+offset and a['physical']==617684+offset,r['key'])
        check(a['draws']==counts[824493+offset:824493+end].sum(),r['key'])
        check(np.array_equal(lookup[offset:end,1],r['starts'])and (lookup[offset:end,0]==2799+i).all(),r['key'])
        check(np.array_equal(lookup[offset:end,3],np.arange(617684+offset,617684+end)),r['key'])
        offset=end
    check(offset==22402,'offset')
    if out:
        (out/'dense158').mkdir()
        write(out/'dense158/manifest159.json',orig+rows)
        for k in ('admitted.json','holdout.json','draws256.json'):shutil.copyfile(root/k,out/k)
    if xbase:
        prompts=read(xbase/'prompts.json')
        sources=read(xbase/'sources.json')
        check(len(sources)==2799,'X base episodes')
        for i,(r,a) in enumerate(zip(rows,admitted)):
            check(r['text'] in prompts and prompts[lookup[a['start']-824493,2]]==r['text'],r['key'])
            sources.append([r['source'],r['folder']])
        if out:
            dest=out/'x186';dest.mkdir()
            write(dest/'prompts.json',prompts);write(dest/'sources.json',sources)
            shutil.copyfile(root/'draws256.npy',dest/'draws.npy')
        for stem,suffix in (('lookup',lookup),('actions',act),('proprio',state)):
            raw=np.load(xbase/(stem+'.npy'),mmap_mode='r')
            arr=np.concatenate((raw,suffix))
            buf=io.BytesIO();np.save(buf,arr,allow_pickle=False);buf.seek(0)
            verify_stream(buf,EXPECTED[stem])
            if out:np.save(dest/(stem+'.npy'),arr,allow_pickle=False)
    return dict(files=20,added=124,physical_added=22402,physical_total=640086,expanded=846895,
                frames=29783,images=89349,windows=int(counts.sum()),drawn=184053,held_out=73,
                checked_185=bool(base),checked_x_arrays=bool(xbase),extracted=bool(out))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    for arg in ('base','xbase','out'):cli.add_argument('--'+arg,type=Path)
    a=cli.parse_args()
    if (a.xbase or a.out)and not a.base:cli.error('--out and --xbase require --base as well')
    print(json.dumps(restore(a.root,a.base,a.out,a.xbase),sort_keys=True))
