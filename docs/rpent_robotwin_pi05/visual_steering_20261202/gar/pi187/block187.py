"""Does 232-row attention improve on CPU prefetch alone? Same deck both sides.
Use the normal segment-4 prefill exit. No interruption of a training worker."""
from pathlib import Path
import sys,os,shutil,fcntl,json,re,time,traceback,subprocess
import midwatch187 as live
import abwidth187 as single
from abwidth187 import f,ab,rc,read,save,SHA,T,D,CK,R
from unittest.mock import patch
import numpy as np
BASE=T/'feed187'
ROOT=T/'block187'
TRIAL=D.parent/'probe187-block-test'
part=3
lo=12500
hi=16500
W=232
def status(key,**data):
    d=dict(state=key,at=time.time(),pid=os.getpid(),**data)
    save(ROOT/'state.json',d)
    print(d,flush=True)
def active():
    assert f.owner() and read(f.Q)['cards']==[5,6] and not any(f.F.glob('hold.*')) and not(f.F/'pause').exists()
    assert read(BASE/'decided.json')['applied']=='candidate' and read(D/'adopt185.json')['sha']==SHA
    assert ab.digest(D/'ahead185.py')==SHA and read(D/'active159.json')['part']==part
    assert read(CK/'retention118.json')['latest']==lo
    x=read(f.J/f'active/64-{part}/lease.json')
    assert x['pid']==live.PID and x['active'] and (x['lo'],x['hi'])==(lo,hi)
    return x
def match(fg,last):
    return fg.get('name')=='pi187_train' and fg.get('phase')=='fill' and fg.get('part')==part and fg.get('at')==last==lo and fg.get('to')==hi
def idle_parent():
    z=Path('/proc',(T/'production-child.pid').read_text().strip())
    assert z.stat().st_uid==os.getuid() and int((z/'stat').read_text().split()[3])==live.PID
    assert (z/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(D/'train142.py'),b'fill']
    assert (live.P/'wchan').read_text().strip()=='do_wait' and (live.P/'stat').read_text().split()[2]=='S'
    return z
def setup():
    assert active() and match(f.curr(),lo) and f.tr.plan()[3:5]==[lo,hi] and idle_parent()
    assert (BASE/'exact-short.py').read_bytes()==single.short((D/'gar_cache124.py').read_bytes(),W)
    assert not ROOT.exists() and not TRIAL.exists()
    ROOT.mkdir();TRIAL.mkdir()
    for name,sha in read(BASE/'plan-width.json').items():
        if name=='active159.json':continue
        assert ab.digest(f.TRIAL/name)==sha
        shutil.copyfile(f.TRIAL/name,TRIAL/name)
    for file in f.J.iterdir():
        if file.name!='draws64.npy':(ROOT/file.name).symlink_to(file,target_is_directory=file.is_dir())
    data=np.load(f.J/'draws64.npy',mmap_mode='r')
    assert data.shape==(8000000,)
    chunk=np.roll(data,-64*lo)
    assert np.array_equal(chunk[:2304],data[lo*64:(lo+36)*64])
    assert min(np.load(f.J/f'active/64-{part}/slots.npy')[chunk[:2304]])>=0
    np.save(ROOT/'draws64.npy',chunk)
    save(TRIAL/'active159.json',dict(part=part,map=str(ROOT/f'active/64-{part}/slots.npy')))
    # Probe only. Require physical query and key sizes from each rank, before the timed steps.
    src=TRIAL/'gar_cache124.py'
    patch_at='        import widthops187'
    hooked=ab.change(src.read_text(),patch_at,patch_at+'''
        if not hasattr(widthops187,'observed'):
            import os as _os
            from pathlib import Path as _Path
            (_Path(__file__).parent/('shape-'+str(_os.getpid()))).write_text(str((q.shape[2],k.shape[2],mask.shape[-2])))
            widthops187.observed=True''')
    single.swap(src,hooked.encode())
    shutil.copyfile(BASE/'exact-short.py',ROOT/'exact-short.py')
    save(ROOT/'plan.json',{p.name:ab.digest(p)for p in TRIAL.iterdir() if p.is_file()})
    code="import train142 as t; p,c=t.prepare('probe');assert c.runner.max_steps==36;from style_data152 import path;assert str(path())=="+repr(str(ROOT))+";print('PROBE_CHECK',c.actor.global_batch_size,p.name)"
    with patch.object(f,'TRIAL',TRIAL):
        subprocess.run([f.tr.PY,'-Bu','-c',code],cwd=TRIAL,env=f.trialenv(''),check=True)
    status('checked')
def one(name,width,fg):
    assert active() and all(ab.digest(TRIAL/k)==v for k,v in read(ROOT/'plan.json').items())
    out=ROOT/name;out.mkdir()
    script=TRIAL/'gar_cache124.py'
    before=script.read_bytes()
    assert not list(TRIAL.glob('shape-*'))
    if width!=1128:single.swap(script,single.short(before,width))
    try:
        with patch.object(f,'TRIAL',TRIAL),patch.object(f,'ROOT',out),patch.object(f,'active',active),patch.object(f,'REC',out/'state.json'):
            status('testing',test=name,width=width)
            doc=f.run_one('candidate',fg)
        logged=sorted(TRIAL.glob('shape-*'))
        actual=[k.read_text()for k in logged]
        assert len(actual)==2 and all(s==str((width,1128,width))for s in actual),actual
        for k in logged:k.rename(out/k.name)
        save(out/'observed.json',actual)
        (TRIAL/'candidate185.json').rename(out/'marker.json')
        return doc
    finally:
        if width!=1128:single.swap(script,before)
def study(fg):
    live.save(f.F/'foreground.json',fg)
    live.save(f.Q,dict(read(f.Q),**fg,stage='gar182_pi187_ab'))
    t0=time.time()
    lease=active()
    assert Path(lease['index'][0]).read_bytes()[::33].count(1)==lease['slots']
    variants=dict(plain=1128,together=W,repeat=1128)
    records={key:one(key,width,fg)for key,width in variants.items()}
    tests=[single.compare(records[key],records['together'])for key in ['plain','repeat']]
    stable=single.compare(records['plain'],records['repeat'])
    ok=all(t['approved']for t in tests) and stable['equal'] and stable['input_matches']==144
    result=dict(approved=ok,comparisons=tests,control=stable,start=t0,seconds=time.time()-t0,
         widths={k:read(ROOT/k/'observed.json')for k in variants},
         measures={k:read(ROOT/k/'candidate-receipt.json') for k in variants})
    save(ROOT/'result.json',result)
    f.tr.owner.idle()
    assert active() and f.curr()==fg
    if ok:
        with patch.object(single,'ROOT',ROOT),patch.object(f,'active',active):
            single.install(W)
    assert f.tr.plan()[3]==lo
    save(ROOT/'decided.json',dict(width=W if ok else 1128,prefetch=True,code=ab.digest(D/'gar_cache124.py'),at=time.time()))
    status('done',combined=ok)
def arm():
    assert read(ROOT/'state.json')['state']=='checked'
    assert active() and idle_parent()
    status('armed')
    while True:
        lease=active()
        assert match(f.curr(),lo)
        count=Path(lease['index'][0]).read_bytes()[::33].count(1)
        if count>=lease['slots']*.94:break
        time.sleep(4)
    def panel(fg):
        study(dict(fg,name='pi187_block_probe',phase='probe',time=time.time()))
    with patch.object(live,'waiting',idle_parent):
        live.exclusive_step(lo,match,panel,status,lambda:None)
    status('returned',selected=read(ROOT/'decided.json')['width'])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['setup']:setup()
    else:
        assert sys.argv[1:]==['arm']
        with (R/'block187.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:arm()
            except BaseException:
                status('failed',error=traceback.format_exc()[-680:])
                raise
