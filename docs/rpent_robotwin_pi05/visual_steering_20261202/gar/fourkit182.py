"""Reconstruct the four derived sets without storing a second copy of their decoded RGB."""
from pathlib import Path
import hashlib,zipfile,io,json,sys,re,os,time,shutil
from collections import Counter
import numpy as np
from assets182 import A,read,save,inspect,AUDIT,digest
from ordertext182 import paired
SOURCES=('rgb.zst','q.npy','execution.npz','views.npy','offsets.npy')
TAGS=['','handover','basket','two-cans','scanner']
def raw(x):return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def fileentry(name):
    e=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
    e.external_attr=0o644<<16
    return e
def metadata(r,info):
    base=read(A/'normal'/str(r['t'])/str(r['i'])/'meta.json')
    assert base['seed']==r['seed'] and base['text']==r['text']
    code=paired(r)
    data=dict(code,scene=base['params'],spp=info['spp'],sha256={n:info['sha256'][n]for n in SOURCES},
              max_abs=info['error'],settle_steps=200,verified_stable=True)
    assert set(code)<=set('key mode scale i t seed valid role col goal cut common n full success stable info_ok drift style text episode task stop control events tag source_text dz_mm teacher goals delta_deg group trigger cmd_err focus release_L_minus_R elapsed carry carry_span'.split())
    assert not re.search(r'([" ]/|[a-z]:[\\/]|authorization|pass(?:word|phrase)|credential|secret|access.token)',raw(data).decode(),re.I)
    return data
def archive(dest,group):
    ids=[r['key']for r,x in group]
    assert all(re.fullmatch('[0-9a-zA-Z_.+-]+',name)and '..'not in name for name in ids)
    assert len(set(ids))==len(ids)
    if not dest.exists():
        tmp=dest.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True)as z:
            for r,x in group:
                sub=r['key']+'/'
                z.writestr(fileentry(sub+'metadata.json'),raw(metadata(r,x)))
                for n in SOURCES:
                    source=A/'frames'/r['key']/n
                    sha=hashlib.sha256()
                    with source.open('rb')as f,z.open(fileentry(sub+n),'w')as w:
                        while buf:=f.read(2**21):sha.update(buf);w.write(buf)
                    assert sha.hexdigest()==x['sha256'][n],(r['key'],n)
        tmp.replace(dest)
    with zipfile.ZipFile(dest)as z:
        assert len(z.namelist())==len(group)*(len(SOURCES)+1)
        for r,x in group:
            label=r['key']+'/metadata.json'
            assert z.read(label)==raw(metadata(r,x))
        assert z.testzip()is None
    return dict(file=dest.name,episodes=len(ids),steps=sum(r['n']for r,x in group),
               starts=sum(x['starts']for r,x in group),sha256=digest(dest),nbytes=dest.stat().st_size,keys=ids)
def transfer(directory):
    AUDIT.mkdir(exist_ok=True);directory.mkdir(parents=True,exist_ok=True)
    items=read(A/'study.json')['items']
    assert len(items)==1909 and len(set(r['key']for r in items))==len(items)
    final=directory/'inventory.json'
    doc=read(final)if final.is_file()else dict(version=182,goal=1909,volumes={})
    # A stable group of complete episodes per volume. Missing IDs never shift another volume.
    for t in range(1,5):
        batch=sorted((u for u in items if u['t']==t),key=lambda r:(r['i'],r['key']))
        for lo in range(0,len(batch),16):
            group=batch[lo:lo+16]
            name=f'{TAGS[t]}-{lo//16:02d}.zip'
            if name in doc['volumes']:
                assert doc['volumes'][name]['keys']==[r['key']for r in group]
                continue
            if not all((A/'frames'/r['key']/'pass.json').is_file()for r in group):continue
            if shutil.disk_usage(directory).free<65*2**30:raise OSError('Archive volume low')
            entry=archive(directory/name,[(r,inspect(r))for r in group])
            doc['volumes'][name]=entry
            doc['episodes']=sum(x['episodes']for x in doc['volumes'].values())
            save(final,doc)
            print(name,doc['episodes'],flush=True)
    if doc.get('episodes')==1909:
        assert sum(v['steps']for v in doc['volumes'].values())==443582
        assert set(r['key']for r in items)==set(k for v in doc['volumes'].values()for k in v['keys'])
        save(directory/'complete182.json',doc)
def pilot(directory):
    directory.mkdir(exist_ok=True,parents=True)
    items=[r for r in read(A/'study.json')['items']if (A/'frames'/r['key']/'pass.json').is_file()][:2]
    assert len(items)==2
    source=directory/'test182.zip'
    result=archive(source,[(r,inspect(r))for r in items])
    from frames182 import Pixels
    with zipfile.ZipFile(source)as z:
        for key in result['keys']:
            for file in (*SOURCES,'metadata.json'):z.extract(key+'/'+file,path=directory)
            meta=read(directory/key/'metadata.json')
            tape=Pixels(directory/key)
            q=np.load(directory/key/'q.npy');n=meta['n']
            labels=np.load(directory/key/'views.npy')
            assert len(tape)==n==len(q)-1
            try:
                for i in [0,n//2,n-1]:
                    assert hashlib.blake2b(tape[i],digest_size=16).digest()==labels[i].tobytes()
            finally:tape.close()
    save(directory/'proof.json',result)
    print(result,flush=True)
if __name__=='__main__':
    os.nice(16)
    {'pack':transfer,'pilot':pilot}[sys.argv[1]](Path(sys.argv[2]).resolve())
