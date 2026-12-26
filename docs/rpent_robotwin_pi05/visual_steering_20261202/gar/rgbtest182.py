"""Offline test of two RGB rules on the frozen 90k 100-step policy. No access to future physics."""
from pathlib import Path
import os,sys,json,csv,time,hashlib,traceback,functools
A=Path(__file__).resolve().parent
M=A.parent
V=M/'round181visual'
G=M.parent
W=G/'handoff182'
H=G/'handoff174/style-selection159'
E=G/'eval174ext'
B=G.parents[2]
O=B/'ops'
N=G/'native141'
sys.path[:0]=list(map(str,[A,N,O,E,V,M,M/'round180watch',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']))
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(p)
OUT=W/'vision90'
AXIS=W/'vision90-turn'
@functools.lru_cache(maxsize=1)
def engine():
    from collect178 import calibrate
    return calibrate()
def turn(head,cal,camera,proposal):
    from grip182 import projection,change_axis,silhouette
    from aspect182 import anisotropy
    return bool(change_axis(projection(head,camera,proposal,cal))and anisotropy(silhouette(head,cal))>=1.4)
def request(open_did,anchor,camera,head,left,q,plan):
    from vision181 import decide
    if open_did:return None
    r=decide(anchor,camera,head,left,q,plan)
    return int(r['action'])if r and r['trigger'] else None

class CameraControl:
    mode="early_pa"
    use=staticmethod(turn)
    def __init__(self,ep):
        self.ep=ep;self.anchor=None;self.opened=False;self.events=[]
    def plan(self,obs,budget):
        self.head=obs['views']['head']['rgb'].copy()
        return dict(channel=self.channel,budget=4,phase='proposal',available=0,goals=[])
    def consider(self,req,packed,result,actions):
        import numpy as np
        from vision181 import rail
        ep=self.ep;cam=ep.meta
        u=np.asarray(actions,dtype=np.float64).copy()
        r=dict(start=int(ep.step),turned=False,opening=None)
        if self.anchor is None:
            self.anchor=rail(self.head,cam)
            if self.use(self.head,engine(),cam,u):
                from contact182 import modify,Arm
                v,a=modify(Arm(ep.task.robot,'left'),u,self.head,cam,engine(),self.mode)
                if a.get('unreachable',0)==0 and a['modified_peak_rad']<=.4:
                    u=v;r.update(turned=True,yaw=a['deg'])
        index=request(self.opened,self.anchor,cam,self.head,packed['wrist_images'][0][0],packed['states'][0],u)
        if index is not None:
            self.opened=True
            u[index:,6]=1.
            r['opening']=int(ep.step)+index
        original=np.asarray(actions)
        np.save(ep.out/f'clean-{ep.step}.npy',original)
        self.events.append(r)
        save(ep.out/'observed182.json',self.events)
        return req,result,u
    def record(self,*args):pass
    def close(self):pass
    def stop(self,step):return False

class AxisControl(CameraControl):
    mode="early_a"
    @staticmethod
    def use(head,cal,camera,proposal):
        from grip182 import projection,change_axis
        r=projection(head,camera,proposal,cal)
        return bool(change_axis(r) and r['ratio']>=1.4)

def axis_cases():
    from grip182 import change_axis
    projection=read(A/'projected182.json')
    earlier=read(OUT/'ledger.json')
    rows=[]
    for r in earlier:
        p=projection[r['tag']]
        alter=change_axis(p) and p['ratio']>=1.4
        # A route using the earlier correction cannot be reused unless the new action agrees.
        assert alter or r['source']!='turn'
        rows.append(dict(r,source='turn'if alter else 'unchanged'))
    assert sum(x['source']=='turn'for x in rows)==80
    AXIS.mkdir(parents=True,exist_ok=True)
    save(AXIS/'ledger.json',rows)

def ledger():
    from vision181 import inputs,rootof,key,rail
    import numpy as np
    labels={x['style']+'-'+x['seed']:x for x in csv.DictReader((V/'vision181_cases.csv').open())}
    rows=[];seen=set()
    for d in read(V/'scan.json'):
        tag=key(d);s=labels[tag]
        src=rootof(d);cam=read(src/'initial.json')['camera']
        head,_,_,plan=inputs(src,0)
        anchor=rail(head,cam)
        yaw=turn(head,engine(),cam,plan)
        opening=None
        # Replay until the first decision that could have changed the original tape.
        for handoff in d['seen']:
            now=handoff['start'];im,wr,q,a=inputs(src,now)
            slot=request(False,anchor,cam,im,wr[0],q,a)
            if slot is not None:
                opening=now+slot;break
        assert (opening is not None)==bool(int(s['trigger'])),tag
        if opening is not None:assert opening==int(s['trigger_t'])+int(s['slot'])-1
        # If the motion did not change, or the modified release already ended the official
        # episode successfully, the archived physical run has a known end. Otherwise replay.
        status='turn' if yaw else 'source' if opening is None else 'released' if int(s['direct_open']) else 'resume'
        assert tag not in seen;seen.add(tag)
        rows.append(dict(tag=tag,original=int(s['direct']),previous=int(s['official']),
            source=status,release=opening,seed=d['seed'],style=d['style'],label=d['label'],
            baseline_steps=int(s['length']),release_steps=s['direct_open_steps'],
            ended=bool(int(s['direct_open']or 0)),stable=s['direct_open_stable']))
    assert len(seen)==768 and sum(r['original']for r in rows)==725 and sum(r['previous']for r in rows)==749
    from collections import Counter
    print('ledger',Counter(r['source']for r in rows),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'ledger.json',rows)
    return rows
if __name__=='__main__' and sys.argv[1]=='index':
    os.nice(11)
    ledger()
    sys.exit(0)
def prepare(root=OUT):
    axis=root==AXIS
    target=80 if axis else 45
    OUT=root
    labels=[d for d in read(OUT/'ledger.json')if d['source']in ('turn','resume')]
    assert len(labels)==target
    (OUT/'branches').mkdir(exist_ok=True)
    entries=[];tasks=[]
    for channel in range(5,9):
        base=H/(('runtime-'if channel==5 else'runtime175-')+'global_step_90000')
        ref=read(base/'plan.json')
        old=next(e for e in ref['entries'] if e['budget']==channel)
        label=Path(old['out']).parents[1].name
        jobs=[d for d in labels if d['label']==label]
        tar=OUT/f'k{channel}'
        tar.mkdir(exist_ok=True)
        code=(base/tar.name/'episode119.py').read_text()
        assert code.count('from verify148 import Controller')==1
        cls='AxisControl' if axis else 'CameraControl'
        code=code.replace('from verify148 import Controller',f'from rgbtest182 import {cls} as Controller')
        assert f'self.gar119.channel={channel}' in code
        compile(code,'episode119.py','exec')
        (tar/'episode119.py').write_text(code)
        dest=OUT/'branches'/label/'formal'/'A'
        dest.mkdir(exist_ok=True,parents=True)
        entries.append(dict(budget=channel,out=str(dest),ref=None,n=len(jobs)))
        tasks.extend((channel,d['seed'])for d in jobs if not (dest/('seed-'+str(d['seed']))/'group141.json').is_file())
    assert sum(r['n']for r in entries)==target
    lanes=min(len(tasks),24)
    jobs=[tasks[i::lanes]for i in range(lanes)]
    cfg=dict(lanes=jobs,entries=entries,model=ref['model'],port=63182)
    save(OUT/'plan.json',cfg)
    return cfg

def worker(card,idx):
    from vulkan182 import init_sapien
    init_sapien(OUT)
    import group141
    assert card in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==str(card)
    for axis,k,seed in read(OUT/'together.json')['lanes'][idx]:
        root=AXIS if axis else OUT
        cfg=read(root/'plan.json')
        plan=dict(cfg,entries=[e for e in cfg['entries'] if e['budget']==k],lanes=[[[seed]]])
        group141.worker(root,card,0,plan)

def together(axis):
    # Launch the two fixed plans with a single model load. The logs and episodes stay separate.
    base=prepare()
    cfgs=[base,prepare(AXIS)] if axis else [base]
    works=[(i,k,s)for i,c in enumerate(cfgs)for line in c['lanes']for k,s in line]
    assert len(set(works))==len(works) and all(c['model']==base['model']for c in cfgs)
    # Recovery continuations and slow scenes first.
    lengths={(5+['normal','fast','careful','lift_high'].index(r['style']),r['seed']):r['baseline_steps']
             for r in read(OUT/'ledger.json')}
    works.sort(key=lambda r:-lengths[r[1:]])
    lanes=min(len(works),24)
    plan=dict(base,lanes=[works[i::lanes]for i in range(lanes)])
    save(OUT/'together.json',plan)
    return plan

def routes(cfg):
    # policy_command selects the original drawer service from the rollout layout.
    from size_runtime import policy_command
    checked=0
    for entry in cfg['entries']:
        for card in (5,6):
            path=Path(entry['out'])/f'batches-g{card}.jsonl'
            cmd=policy_command(['--max-batch','16','--metrics',str(path)])
            assert Path(cmd[2]).name=='cabinet_policy73.py' and cmd[3:5]==['serve','normal'],cmd[2:5]
            assert cmd[cmd.index('--max-batch')+1]=='16'
            checked+=1
    return checked

def run():
    import group141
    from eval142 import adapt
    test=adapt(group141.execute,[
        ("HERE/'resident141.py'",repr(str(E/'eval142_policy.py'))),
        ("HERE/'group141.py'",repr(str(Path(__file__).resolve()))),
        ("sum(len(s) for l in cfg['lanes'] for s in l)","item['n']")])
    axis=len(read(AXIS/'checks.json'))==80 if (AXIS/'checks.json').is_file() else False
    cfg=together(axis)
    assert routes(cfg)==8
    if cfg['lanes']:test(OUT,cfg,str(O))
    check()
    if axis:check(AXIS)

def check(root=OUT):
    carried={x['tag']:x for x in read(W/'vision90/paired.json')['episodes']} if root==AXIS else {}
    OUT=root
    from vision181 import inputs,rootof,key
    import numpy as np
    cases={key(r):r for r in read(V/'scan.json')}
    summary=[];outputs=[]
    for r in read(OUT/'ledger.json'):
        tag=r['tag'];role=r['source'];old=rootof(cases[tag])
        x=dict(tag=tag,style=r['style'],seed=r['seed'],source=role,direct=r['original'],preview=r['previous'])
        if role=='unchanged':
            x=dict(carried[tag])
            assert x['source']!='turn' and x['seed']==r['seed']
        elif role=='source':
            x.update(success=r['original'],steps=r['baseline_steps'])
        elif role=='released':
            rec=read(V/'trials'/(tag+'-direct_open.json'))
            assert rec['success'] and rec['err']<1e-5
            x.update(success=1,steps=rec['steps'],stable=int(rec['stable']))
        else:
            sub=OUT/'branches'/r['label']/'formal'/'A'/f"seed-{r['seed']}"
            assert (sub/'group141.json').is_file()
            rec=read(sub/'result.json')
            observed=read(sub/'observed182.json')
            assert observed[0]['turned']==(role=='turn')
            change=0 if role=='turn'else next(z['start']for z in observed if z['opening']is not None)
            if role=='resume':assert any(z['opening']==r['release']for z in observed)
            maxdiff=0.
            for t in range(0,change+1,100):
                a=inputs(old,t);b=inputs(sub,t)
                assert all(np.array_equal(x,y)for x,y in zip(a[:3],b[:3])),(tag,t,'observation')
                delta=float(np.max(abs(np.load(sub/f'clean-{t}.npy')-a[3])))
                maxdiff=max(maxdiff,delta)
                assert delta<=1e-5,(tag,t,delta)
            assert r['seed']==rec['seed']and (rec['native_success']or rec['steps']==700)
            x.update(success=int(rec['native_success']),steps=rec['steps'],delta=maxdiff,events=observed)
        outputs.append(x)
    for s in ['normal','fast','careful','lift_high','all']:
        rows=[r for r in outputs if s=='all'or r['style']==s]
        assert len(rows)==(768 if s=='all'else 192)
        summary.append(dict(style=s,direct=sum(r['direct']for r in rows),preview=sum(r['preview']for r in rows),
            rgb=sum(r['success']for r in rows),gained=sum(r['success']and not r['direct']for r in rows),
            lost=sum(r['direct']and not r['success']for r in rows),same=sum(r['success']==r['preview']for r in rows)))
    save(OUT/'paired.json',dict(summary=summary,episodes=outputs))
    print(*summary,sep='\n',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[4]),int(sys.argv[5]))
    elif sys.argv[1]=='routes':
        cfg=together(True)
        print(len(cfg['lanes']),sum(map(len,cfg['lanes'])),routes(cfg),routes(read(AXIS/'plan.json')))
    elif sys.argv[1]=='prep':print(len(prepare()['lanes']))
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='axis':axis_cases();print(sum(map(len,together(True)['lanes'])))
    elif sys.argv[1]=='paired':check();check(AXIS)
    elif sys.argv[1]=='check':check()
    else:raise ValueError(sys.argv[1])
