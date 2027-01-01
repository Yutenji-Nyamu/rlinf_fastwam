"""Same-observation prompt tests on pinned pi187. Cases select launch order only."""
import sys,os,json,time,hashlib,fcntl
from pathlib import Path
W=Path(__file__).resolve().parent;R=W.parent/'work187'
sys.path.insert(0,str(R))
import suite187 as a
import trial190 as tr
import numpy as np
T=a.H/'pi187';M=T/'mid100';D=a.U/'ten-mid-gar187-five-100000'
V=T/'prompt192';V.mkdir(exist_ok=True)
pin=M/'pinned/global_step_100000'
rev=a.w.read(M/'pinned.json')['sha256']
KEYS=[
'右手拉开抽屉时保留支撑。已夹住物品就先越沿，在松手前确认落点进了开口，别拖到下一整段再看。',
'交接是连续配合。首抓对准就完整执行首段，不在抬起途中换稿。接收手只夹到边缘时先保留递出手支撑，确认接稳再松。',
'已对准罐身时，保留原稿连续抓、提、送到篮口，不要刚合爪就在半空重画。若已抓空，按新图重定位，张爪从正上方对准，闭合前先复看，不要一路压向桌面。',
'先让两手完成已对准的抓取和提起，不在刚合爪时改稿。夹空时只修空手，持罐手继续支撑，入盒前核对盒沿。',
'抓握和扫码对准要连贯。两手抓点都合理就走完整段，不在抬起或对准途中截断。确认抓空或持续错开才重画。']
def name(t,s):return f'{t}-{s}-pi'
def ordered():
    rows=a.w.read(W/'priority191/physics-audit.json')
    assert len(rows)==240 and all(x['base_error']==0 for x in rows)
    chosen=[r for r in rows if not(r['a'] and r['p'])]
    assert len(chosen)==64 and sum(r['a'] for r in chosen)==21
    chosen.sort(key=lambda r:(0 if (r['t'],r['s'])==(2,160) else 1 if r['t']==2 else 2, -r['n']))
    return [name(r['t'],r['s'])for r in chosen]
def sets(tag):
    if tag=='brief':return ordered()
    items=a.w.read(V/(tag+'.json'));assert set(items)<=set(a.manifest())
    return items
def folder(tag):return a.U/('learn188-dev192-'+tag)
def highlift(draft):
    # Only inferred hand motion is visible online. A projected height alone is not a failure.
    from pack187 import pose
    for side,q in enumerate(draft.reshape(160,2,7).transpose(1,0,2)):
        closed=(q[:,6]<=.5).astype(int)
        e=np.flatnonzero(np.diff(closed)>0)+1
        if not e.size or e[0]>100:continue
        j=int(e[0])
        opened=np.flatnonzero((np.diff(closed)<0)&(np.arange(159)>=j))+1
        k=int(opened[0])if len(opened)else 160
        if k-j<=12:continue
        pts=np.asarray([pose(side,row)[0] for row in q[j:k]])
        rise=float(np.max(pts[:,2])-pts[0,2])
        spikes=np.flatnonzero(np.linalg.norm(np.diff(pts,axis=0),axis=1)>.05)
        if rise>.50 and spikes.size and spikes[0]>8:
            cut=int(j+spikes[0]-2)
            return (f'持罐草稿将抬高{rise*100:.0f}厘米，约第{cut+3}步起急甩。若抓点可靠，保留闭爪，'
                    f'先执行到第{cut}步复看罐是否随手，接着低速送至篮口。别为改落点先重画首抓。')
    return ''
def raised(act):
    """First planned lift after both grips have closed, using no scene labels."""
    import pack187
    if act is None:return 0
    arms=[]
    for side,q in enumerate(act.reshape(160,2,7).transpose(1,0,2)):
        crossed=np.flatnonzero((q[:-1,6]>.45)&(q[1:,6]<=.45))+1
        if not len(crossed):return 0
        j=crossed[0]
        p=np.array([pack187.pose(side,v)[0][2]for v in q])
        good=(np.arange(len(p))>j)&(p-p[j]>=.05)&(q[:,6]<.45)
        arms.append(good)
    k=np.flatnonzero(arms[0]&arms[1])
    return int(k[0]+1) if len(k) else 0
def prompt(t,step,tag,cam=None,K=None,E=None,act=None,v=1,out=None,num=0):
    if tag=='pivot':
        if t==0 and step>=120:
            return ('先让右手拉足开口。左手还闭着时，确认物品在两指之间且投影越过前沿。'
                    '松手时看物品底部是否已经低于前沿，桌面黑块或阴影不能证明放入。'
                    '若物品仍在桌面，允许按新位置重新抓取。')
        if t==2 and step>0:
            return ('若已抓起，注意暂停会重画后半段。不要反复停在篮沿。罐底对准篮内且有净空就连贯放下并开爪。'
                    '偏向篮外时只修正开爪前的落点，保持夹紧直到罐底进入篮内。')
        if t==4 and step>=120:
            return ('两手已持稳但尚未扫中时，检查扫码头发光端指向和标签面朝向。'
                    '持续错开就一起调整两手的相对位置或朝向。避免只改爪宽或重复等待。')
        # Fall back to the frozen round-five recipe, even if the live defaults change.
        tag=['brief','brief','repeat','refine','brief'][t]
    if tag=='production':
        cfg=a.w.read(W/'selected192.json')
        tag=cfg['variant'][t]
        if tag=='original':return ''
    text='本次操作要点。短停会丢弃剩余原稿，下一次从新图重新生成。'+KEYS[t]
    if tag=='anchor' and t==4:
        if step==0:
            return '先完成两手抓取和起抬，再在相向对准前看一次腕图。若两爪都已对准且约第 55 步闭合，通常可先执行约 100 步。观察会重画余段。'
        return '先分别看扫码器和茶盒是否离桌，若有空手只重抓这一手。双持稳定就让对准动作连贯完成。持续偏离才修扫码头和盒面的相对位置。'
    if tag=='anchor' and t==1:
        return '在接触高度水平扫过积木会将它推开，若已发生偏移，先张开撤手再按新位置下落。抓点对准就连贯提起，接收手接牢再松。'
    if tag=='anchor' and t==3:
        return '在夹住并提离桌面后看一次两手腕图，先确认两罐都离桌，空手先撤起重新对准，另一手保持。双持后避开盒边再下放。'
    if tag=='anchor' and t==2:
        if step==0 and v==1 and act is not None:
            alert=highlift(act)
            if alert:return alert
        return text
    if tag=='repeat' and t==0:
        if step==0:return KEYS[t]
        return ('把手已拉开后，在左手刚提起物品、尚未越沿时就复看一次，保持闭合。'
                '物品离桌且仍夹在左爪，再连贯越沿至开口内松手，不用连续暂停。')
    if tag=='repeat' and t==4:
        if step==0:
            j=raised(act)
            if j:return (f'草稿第{j}步两爪闭合后都已抬高 5 厘米。此时还不能确定物体跟手。'
                         f'若抓点无明显错误，先执行到第{j}步看两处原位置和腕图，再让两手靠拢。')
        return ('若原位置明显留着物品，保住另一手，空手张开、回到物品正上方再抓。'
                '若都已离桌，保持夹持，让对准连贯完成。若持续错开，在同一时刻给扫码头和盒面各一个相向位置，别只追一只手。')
    if tag=='repeat' and t==3:tag='refine'  # complete the dual-can held and regression controls
    if tag in ('repeat','grip') and t==2:
        if tag=='grip' and step>0:
            return prompt(t,step,'pivot')
        if step==0 and v==1 and cam is not None:
            from sight192 import measure,cylinder
            try:
                items=measure(cam,K,E,act,t)
                a.w.save(out/f'sight-{num:03d}.json',items)
                advice=cylinder(items)
                if advice:return advice
                if tag=='repeat' and highlift(act):return '已对准罐身。搬运时轨迹有急甩风险，先看放罐点是否在篮口中心，明显偏离就只改开爪前持罐手的落点，保留抓法。'
            except (AttributeError,IndexError,ValueError,RuntimeError,TypeError) as exc:
                a.w.save(out/f'sight-{num:03d}.json',dict(unavailable=type(exc).__name__))
        if step==0 and v>1:
            if tag=='grip':
                from sight192 import cylinder
                m=out/'sight-000.json' if out is not None else None
                rows=a.w.read(m) if m and m.is_file() else []
                if not isinstance(rows,list) or not rows or not cylinder(rows):return text
            return '在合爪前后连续几步比较指垫中心与罐心。接近就先执行到起抬，再看罐是否随手，别因单个时刻数值不准丢掉整份抓取。'
        return text
    if tag!='refine':return text
    if t in (1,2,3) and step==0 and v==1 and cam is not None:
        from sight192 import measure,tip
        try:
            items=measure(cam,K,E,act,t)
            a.w.save(out/f'sight-{num:03d}.json',items)
            measured=tip(items,t)
            if measured:return text+' '+measured
        except (AttributeError,IndexError,ValueError,RuntimeError,TypeError) as e:
            a.w.save(out/f'sight-{num:03d}.json',dict(unavailable=type(e).__name__))
    if t==0 and step>=120:
        return '若已夹住而落点不明，执行到越过前沿就重新观察，给新稿留出搬运和放下的时间，不要等张爪前最后一刻。'
    if t==2:
        return text+' 送罐若明显偏沿，在开爪前留出调整距离，校正落点。夹空后先抬高张爪，不横扫找罐。'
    if t==4 and step>=120:
        return '若已双持，保留夹持。让扫码头正对物品标签，必要时只在同一时刻给双手各一个位置目标，缩小偏差。'
    return text
def budget12(step,limit,used,version=1):
    if not (0<=step<limit and 0<=used<12 and 1<=version<=3 and used>=version-1):
        raise ValueError('invalid review state')
    before=12-used+version-1
    future=min((limit-step-1)//160,before-1)
    here=min(3,before-future)
    if version>here:raise ValueError('exhausted')
    return dict(block_max=3,episode_max=12,block_call=version,episode_call=used+1,
                remaining_here=here-version,remaining_total=11-used,reserved_future=future)
def verify12(rows,rev):
    from receipt187 import used
    for r in rows:
        assert r['revision']==rev and r['protocol']=='budget12' and r['settle']==0
        assert 1<=r['calls']==len(r['history'])<=12
        assert sum(h.get('executed',0)+sum(y['executed']for y in h.get('autonomous_tail',[]))for h in r['history'])==r['steps']
        for j,h in enumerate(r['history']):
            assert budget12(h['start'],[700,800,700,800,500][r['t']],j,h['version'])==h['budget']
    return dict(protocol='budget12',wins=sum(x['success']for x in rows),usage=used(rows))
def install(tag):
    import inspect,types
    # Keep the same model. The second test also measures visible depth at first contact.
    src=inspect.getsource(tr.driver)
    src=src.replace('    v.describe=describe',"""    x="                path=out/f'frame-{len(history):03d}.json';put(path,data)"
    src=replaces(src,x,"                data['plan']+='\\\\n'+prompt(t,ep.step,variant,task.cameras,intr[0],extr[0],act,version,out,len(history))\\n"+x)
    for left,right in [("from short190 import reserve as budget","from trial192 import budget12 as budget"),("len(history)==10","len(history)==12"),("10-len(history)-1","12-len(history)-1"),("len(history)<10","len(history)<12"),("protocol='budget10'","protocol='budget12'")]:src=replaces(src,left,right)
    v.prompt=prompt;v.variant=variant
    v.describe=describe""")
    if tag=='production':
        assert src.count('task-reobserve-v2-tail')==1
        src=src.replace('task-reobserve-v2-tail','task-reobserve-v3-12-depth')
    ns=dict(vars(tr),prompt=prompt,variant=tag)
    exec(compile(src,'trial192-driver','exec'),ns)
    ns['driver']()
    return sys.modules['review10driver']
def compare(tag,write=True):
    out=folder(tag);data=[];counter={}
    orig={(r['t'],r['s']):r for r in a.w.read(W/'priority191/physics-audit.json')}
    for key in sets(tag):
        f=out/key/'result.json'
        if not f.exists():continue
        new=a.w.read(f);old=a.w.read(D/key/'result.json')
        assert new['revision']==rev==old['revision'] and new['seed']==old['seed'] and new['t']==old['t']
        i=new['t'];s=new['seed']
        ref=orig[i,s];kind=ref['mode']
        same=np.array_equal(np.load(out/key/'frame-000.npy'),np.load(D/key/'frame-000.npy'))
        assert same,key
        group=counter.setdefault(kind,[0,0,0,0,0])
        for k,z in enumerate([1,old['success'],new['success'],old['calls'],new['calls']]):group[k]+=int(z)
        def first(x):return [x['history'][0]['asked']['decision'],x['history'][0].get('executed',0)]
        data.append(dict(t=i,seed=s,kind=kind,before=int(old['success']),after=int(new['success']),same_first=same,calls=[old['calls'],new['calls']],first=[first(old),first(new)],n=new['steps']))
    print('stats',tag,len(data),counter,flush=True)
    if write:a.w.save(out/'pairs192.json',dict(tag=tag,groups=counter,rows=data))
    return data
def run(tag):
    a.SPOOL=a.V/'learn188';a.verify=verify12;a.__file__=str(Path(__file__).resolve())
    ck=pin;out=folder(tag)
    if sys.argv[1]=='client':
        a.live_driver=lambda extended=False:install(tag)
        a.resident(Path(sys.argv[2]),int(sys.argv[3]))
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    assert rev==a.w.revision(ck)
    assert set(ordered())<=set(a.manifest())
    if sys.argv[1]=='check':
        m=install(tag);assert budget12(600,700,11)['remaining_total']==0;print('checked',len(sets(tag)),m.variant,rev,a.SPOOL,flush=True);return
    if sys.argv[1]=='compare':compare(tag);return
    assert sys.argv[1]=='run'
    keys=sets(tag);out.mkdir(exist_ok=True)
    assert len(set(keys))==len(keys)
    a.manifest=lambda:keys
    if (out/'done.json').exists():return
    assert a.w.read(R.parent/'five182/foreground.json')['name']=='pi187_astra_dev192'
    assert not(a.SPOOL/'done').exists()
    a.w.save(out/'model187.json',dict(ck=100000,sha256=rev,protocol='budget12',variant=tag))
    a.w.save(out/'keys.json',keys)
    a.w.save(out/'prompts192.json',dict(tasks=KEYS,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    res=a.review(ck,rev,out)
    x=compare(tag)
    assert len(x)==len(keys)
    a.w.save(out/'done.json',res)
    if tag=='pivot' and (V/'fixed.ready').is_file() and not (V/'fixed/validated.json').exists():
        import subprocess
        with (V/'fixed.log').open('ab')as log:
            ret=subprocess.run([sys.executable,'-Bu',W/'fixed192.py','test'],cwd=W,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        print('same commands comparison',ret.returncode,flush=True)
    if tag=='anchor' and (V/'check-render.ready').exists() and not(V/'boundaries/validated.json').exists():
        import subprocess
        with (V/'boundaries.log').open('ab')as log:
            ret=subprocess.run([sys.executable,'-Bu',W/'rendercheck192.py','test'],cwd=W,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        print('boundary comparison',ret.returncode,flush=True)
if __name__=='__main__':
    run(Path(sys.argv[2]).name.split('-')[-1] if sys.argv[1]=='client' else sys.argv[2])
