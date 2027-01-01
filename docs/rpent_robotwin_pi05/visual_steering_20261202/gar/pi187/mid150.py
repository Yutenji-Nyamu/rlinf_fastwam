"""Same 50k panel at 150k. Local controls still run when the reviewer is offline."""
from pathlib import Path
import json,sys,os,time,subprocess
import mid187 as panel
from mid187 import w,a
ROOT=a.H/'pi187/mid150'
OUT=a.U/'ten-mid-gar187-five-150000'
TRAIN=w.JOBS/'gar187-five/checkpoints/global_step_150000'
PIN=ROOT/'pinned'/TRAIN.name
def configure():
    panel.ROOT=ROOT
    panel.STEP=150000
    panel.OUT=OUT
    panel.CK=PIN
    panel.AUTO=ROOT/'autonomous'
    panel.REG=ROOT/'reaction'
    panel.STYLE=ROOT/'styles'
def pending():
    return (ROOT/'local-ready.json').exists() and not (ROOT/'done.json').exists()
def reviewed(rev):
    if (OUT/'usage.json').exists():
        assert w.read(OUT/'model187.json')['sha256']==rev
        return True
    try:
        totals=a.review(PIN,rev,OUT)
    except a.ReviewerOffline:
        w.idle()
        return False
    w.save(OUT/'usage.json',totals)
    w.idle()
    return True
def resume():
    if not pending():return (ROOT/'done.json').is_file()
    configure()
    rev=w.read(ROOT/'pinned.json')['sha256']
    assert w.revision(PIN)==rev==w.read(ROOT/'local-ready.json')['sha256']
    if not reviewed(rev):return False
    from three187 import compare
    w.save(ROOT/'three.json',panel.verify(rev))
    from coverage193 import report
    w.save(ROOT/'coverage193.json',dict(report(OUT),review_version=a.astra.REVIEW,sha256=rev))
    w.save(ROOT/'paired-report.json',compare(OUT,panel.AUTO,panel.REG,panel.mid.PANEL,rev))
    hits=w.read(ROOT/'hits.json')
    assert hits['pairs']==48 and hits['probes']==188
    w.save(ROOT/'done.json',dict(**panel.plan(),review_profile=a.REVIEW_PROFILE,review_version=a.astra.REVIEW,sha256=rev,time=time.time(),follow=hits))
    (OUT/'standby.json').unlink(missing_ok=True)
    return True
def run():
    configure()
    if (ROOT/'done.json').exists():return
    if pending():resume();return
    w.idle()
    ROOT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    panel.CK=TRAIN
    rev=panel.pin()
    assert rev==w.revision(PIN)
    if (OUT/'model187.json').exists():assert w.read(OUT/'model187.json')['sha256']==rev
    w.save(OUT/'model187.json',dict(sha256=rev,ck=150000,model='gar187-five',review_profile=a.REVIEW_PROFILE,review_version=a.astra.REVIEW))
    with (ROOT/'follow.log').open('ab') as f:
        p=subprocess.Popen([sys.executable,'-Bu',Path(__file__).resolve(),'follow'],cwd=a.R,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=f)
    try:
        reviewed(rev)
        panel.work(rev)
    finally:
        p.wait()
    assert p.returncode==0
    w.save(ROOT/'local-ready.json',dict(sha256=rev,physics=624,follow=w.read(ROOT/'hits.json')))
    resume()

if __name__=='__main__':
    configure()
    if sys.argv[1:]==['check']:
        plan=panel.plan()
        assert plan['physics']==864 and plan['ck']==150000 and plan['follow_generations']==188
        assert panel.HERE.name=='mid187.py'
        print(plan)
    elif sys.argv[1:]==['follow']:
        w.save(ROOT/'hits.json',panel.cpu(PIN,ROOT/'result.json'))
    elif sys.argv[1:]==['run']:run()
    else:raise ValueError(sys.argv)
