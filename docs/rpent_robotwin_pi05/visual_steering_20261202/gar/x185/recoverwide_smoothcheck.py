"""Re-run the same paired comparisons and actual substep checks on the replacement episode."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback,importlib
from recoverwide import H,D,pack,read,save,digest,load
F=D/'alternative'
T=F/'audit'
K='xrecover186-0-53-smooth'
def check():
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(13);pack.init()
    fk=xdata.FK();encode=encoder();arms=arm183.load(xdata.KIN)
    r,=read(F/'frozen.json')['items'];assert r['key']==K
    (T/'candidate').mkdir(exist_ok=True,parents=True)
    for ext in ('.npz','.json'):
        path=F/'candidate'/(K+ext)
        if not (T/'candidate'/path.name).exists():os.link(path,T/'candidate'/path.name)
        assert os.path.samefile(path,T/'candidate'/path.name)
    record={}
    for tag in ('impulse','control','transfer','issued','quality','terminal','origin','clipped','timing','trace'):
        mod=importlib.import_module('recoverwide_'+tag);mod.D=T
        sub='diagnosis' if tag=='control' else tag
        path=T/sub/(K+'.json');path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):
                if tag in ('impulse','trace'):mod.one(r)
                elif tag in ('quality','origin'):mod.check(r,arms,fk,encode)
                elif tag=='clipped':mod.one(r,fk,encode)
                elif tag=='timing':save(path,mod.data(r,fk,encode)[0])
                else:mod.one(r,arms,fk,encode)
        record[tag]=read(path)
        print(tag,record[tag].get('binary',{}),flush=True)
    proof=read(F/'issued'/(K+'.json'))
    assert all(proof[key]==record['issued'][key]for key in ('control','encoded','observed','plain'))
    assert record['quality']['physical']['stable']and record['issued']['binary']['stable']
    save(D/'smoothcheck.json',dict(items=[record]))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:check();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:
        from cpu import AP,B,cfg
        assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
        subprocess.run([AP,'-Bu',Path(__file__).resolve(),'worker'],cwd=B/'rpent',env=cfg,check=True)
