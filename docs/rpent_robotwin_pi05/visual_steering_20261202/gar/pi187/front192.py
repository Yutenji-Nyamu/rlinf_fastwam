"""Use the verified 200k controller. Resume the incomplete RPent baseline after the 150k panel."""
import front190 as f
from front190 import R,E,T,h,owner,sys,os,subprocess,read,fcntl,time,traceback
W=R.parent/'work188'
D=T/'pure188';S=T.parent/'astra187/v2/pure188'
orig=f.route
before=f.interlude
def route(i):
    items=[s.replace('budget10','budget12')for s in orig(i)]
    pure=[r for r in items if r.startswith('pure Astra ')]
    if pure:
        items.remove(pure[0])
        if not (D/'done.json').exists():
            if i<=3:items.insert(4-i,'pure Astra RPent remaining after 150k panel, no GAR')
            else:items.insert(max(0,len(items)-2),pure[0])
    return items
def interlude(at):
    before(at)
    if at!=150000 or (D/'done.json').is_file():return
    owner.idle()
    if (D/'hold').exists():(D/'hold').rename(D/f'held114k-{time.time_ns()}')
    (S/'ready').touch()
    for _ in range(40):
        if (S/'pc-pi').exists() and time.time()-(S/'pc-pi').stat().st_mtime<120:break
        time.sleep(1)
    else:return
    if not f.check_mid(150):return
    f.publish(3)
    owner.stage('pi187_astra_native240',phase='eval',at=at,steps=200000)
    f.status('native_after_mid150',completed=len(list(D.glob('*/result.json'))))
    with (D/'remaining150.log').open('ab')as log:
        code=subprocess.run([sys.executable,'-Bu',W/'native192.py','run'],cwd=W,stdout=log,stderr=log).returncode
    owner.idle()
    h.save(D/'at150.json',dict(code=code,at=time.time(),completed=len(list(D.glob('*/result.json')))))
    f.publish(4)
def arm():
    f.verify()
    assert h.owner() and f.check_mid(100)
    assert read(f.job/'retention118.json')['latest']<124500
    while h.owner():
        fg=h.curr()
        step=read(f.job/'retention118.json')['latest']
        if fg.get('name')=='pi187_train':
            f.synchronize(2)
            if fg.get('part')==29 and fg.get('phase')=='run' and step==124500:return f.transfer()
        f.status('armed',saved=step,part=fg.get('part'),prior=h.PID,order=route(2))
        time.sleep(12)
def main():
    f.route=route;f.interlude=interlude
    f.tr.bind()
    if sys.argv[1]=='check':
        assert f.check_mid(100) and not f.check_mid(150)
        assert route(2)[2].startswith('pure Astra') and 'to 200000' in route(2)[3]
        assert (W/'native192.py').is_file() and f.verify()[-1]==200000
        assert h.owner()
        print(route(2)[:5],flush=True)
        return
    with (E/'front.lock').open('a+')as once:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if sys.argv[1:]==['arm']:arm()
            elif sys.argv[1:]==['resume'] and (E/'boundary125').is_dir():f.continue_full()
            else:raise ValueError('check, arm or resume')
        except BaseException:
            f.status('attention',detail=traceback.format_exc()[-950:]);raise
if __name__=='__main__':main()
