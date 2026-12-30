"""Verify the 14 ModelScope files. Optional restoration into a new directory only.

  python msplus187_restore.py gar/187-recovery
  python msplus187_restore.py gar/187-recovery --base joint185/dense158/manifest159.json --out fresh-187
  python msplus187_restore.py gar/187-recovery --base joint185/dense158/manifest159.json --xbase x186 --out fresh-187

The 108 parquet episodes are loaded separately as before. An existing 186-based X186
deck, if supplied, provides the original 846895 expanded rows and 640086 physical IDs.
"""
from pathlib import Path
import argparse,hashlib,io,json,zipfile,shutil
from collections import Counter
import numpy as np
INDEX='ec8f1723dce7e64a0210861ce8fe0bc891853783f864f5120e32d67b1d7c5256'
README='092453e3e02f8209143ee8e938f13a63497c2392314884dae2e9a2b6ee307dae'
EXPECTED={
 'lookup':'fe3235d3ece5373305c46cf74a7a8d7383a561753f0fcb3f74e7a8b2795e115e',
 'actions':'8da31b52529bce4b21fccf3703e23985ebda27bc07339c73142921a9b4fc1868',
 'proprio':'949e0f50471dcf25a8c65fc00da63b4a703d76a50b04259b62632389e51382ef'}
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
    verify(root/'delta187.json',INDEX)
    meta=read(root/'delta187.json')
    rows=meta['items'];files=meta['files']
    check(len(files)==12 and len(rows)==58,'manifest dimensions')
    check(len(set(r['key']for r in rows))==len(set((r['t'],r['seed'])for r in rows))==58,'duplicate')
    check(all(r['control_space']=='qpos'and r['stable']and r['success']for r in rows),'verified')
    check(sum(r['n']for r in rows)==13928 and sum(len(r['starts'])for r in rows)==10948,'sizes')
    check(Counter(r['t']for r in rows)=={0:2,1:17,2:23,4:16},'tasks')
    for name,entry in files.items():
        path=root/name
        check(path.stat().st_size==entry['bytes'],name)
        verify(path,entry['sha256'])
    table={r['key']:r for r in rows}
    admitted=read(root/'admitted.json')
    check([v['key']for v in admitted]==list(table),'order')
    holdout=read(root/'holdout.json')
    check(sum(len(v['after']) for v in holdout)==64,'held-out cases')
    used=set((r['t'],r['seed']) for r in rows)
    check(not any((z['task'],i) in used for z in holdout for i in z['after']),'overlap')
    early=np.bincount(np.load(root/'draws256.npy')[:7680000],minlength=857843)
    counts=np.bincount(np.load(root/'draws256.npy'),minlength=857843)
    check(len(counts)==857843 and counts.sum()==12800000 and counts[846895:].sum()==118190,'draws')
    state=np.load(root/'state20.npy');act=np.load(root/'issued20.npy');lookup=np.load(root/'lookup-extra.npy')
    check(state.shape==act.shape==(10948,20) and lookup.shape==(10948,4),'labels')
    check(np.isfinite(state).all() and np.isfinite(act).all(),'nonfinite')
    if base:
        orig=read(base)
        check(len(orig)==2815 and len({v['key']for v in orig+rows})==2873,'186 dense manifest')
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
        check(a['start']==846895+offset and a['physical']==640086+offset,r['key'])
        check(a['draws']==early[846895+offset:846895+end].sum(),r['key'])
        check(np.array_equal(lookup[offset:end,1],r['starts'])and (lookup[offset:end,0]==2923+i).all(),r['key'])
        check(np.array_equal(lookup[offset:end,3],np.arange(640086+offset,640086+end)),r['key'])
        offset=end
    check(offset==10948,'offset')
    if out:
        (out/'dense158').mkdir()
        write(out/'dense158/manifest159.json',orig+rows)
        for k in ('admitted.json','holdout.json','draws256.json'):shutil.copyfile(root/k,out/k)
    if xbase:
        prompts=read(xbase/'prompts.json')
        sources=read(xbase/'sources.json')
        check(len(sources)==2923,'X base episodes')
        for i,(r,a) in enumerate(zip(rows,admitted)):
            check(r['text'] in prompts and prompts[lookup[a['start']-846895,2]]==r['text'],r['key'])
            sources.append([r['source'],r['folder']])
        if out:
            dest=out/'x186';dest.mkdir()
            write(dest/'prompts.json',prompts);write(dest/'sources.json',sources)
            full=np.load(root/'draws256.npy')
            shutil.copyfile(root/'draws256.npy',dest/'draws50.npy')
            np.save(dest/'draws.npy',full[:7680000],allow_pickle=False)
            verify(dest/'draws.npy',read(root/'draws256.json')['parent_30k'])
        for stem,suffix in (('lookup',lookup),('actions',act),('proprio',state)):
            raw=np.load(xbase/(stem+'.npy'),mmap_mode='r')
            arr=np.concatenate((raw,suffix))
            buf=io.BytesIO();np.save(buf,arr,allow_pickle=False);buf.seek(0)
            verify_stream(buf,EXPECTED[stem])
            if out:np.save(dest/(stem+'.npy'),arr,allow_pickle=False)
    return dict(files=14,added=58,physical_added=10948,physical_total=651034,expanded=857843,
                frames=13928,images=41784,windows=int(counts.sum()),drawn=118190,held_out=64,
                checked_186=bool(base),checked_x_arrays=bool(xbase),extracted=bool(out))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    for arg in ('base','xbase','out'):cli.add_argument('--'+arg,type=Path)
    a=cli.parse_args()
    if (a.xbase or a.out)and not a.base:cli.error('--out and --xbase require --base as well')
    print(json.dumps(restore(a.root,a.base,a.out,a.xbase),sort_keys=True))
