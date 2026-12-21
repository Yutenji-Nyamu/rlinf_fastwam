"""GAR progress and guard decisions. Archive adapter below is separate from the causal functions."""
import json
from pathlib import Path
import numpy as np
from progress137 import features
from cabinet_slots import OPEN_TRAVEL_M
from cabinet_regrasp_slots import FirstFault
from cabinet_route112 import classify, pull_alert
from cabinet_judge75 import placement, carry_risk
from cabinet_recenter_slots import carrying

ROLES = ('pick','align','place','grab_end','close_end','release_end',
         'lift','pull','approach','front','grab_start','close_start','release_start')

def marks(spans):
    return np.array([(spans[r][1] if r in spans else
                      spans[r.split('_')[0]][1] if r.endswith('_end') else
                      spans[r.split('_')[0]][0]-1) for r in ROLES])

def facts(w):
    """w: object, drawer goal, L/R TCP, L/R opening, handle, L/R contact bits. Row 0 = reset."""
    rel=w[:,:3]-w[:,6:9]
    bar=w[:,14:17]-w[:,9:12]
    past=np.maximum(np.arange(len(w))-8,0)
    travel=w[0,4]-w[:,4]
    lift=w[:,2]-w[0,2]
    return dict(dist=np.linalg.norm(rel[:,:2],axis=1),handle=np.linalg.norm(bar,axis=1),
        held=w[:,17]==3,gripped=w[:,18]==3,travel=travel,lift=lift,
        goal=np.max(abs(w[:,:2]-w[:,3:5]),axis=1),
        slip=np.linalg.norm(rel-rel[past],axis=1),offset=rel,bar=bar)

def signature(q,w):
    # Distances in metres; 10 cm and 1 radian have comparable weights.
    s=facts(w)
    return np.c_[features(q),10*s['offset'],10*s['bar'],10*s['travel'],10*s['lift'],
                 10*s['goal'],10*s['slip'],.25*s['held'],.25*s['gripped']]

def estimate(reference,query,ticks,allowed):
    """Use the closest time from each *other* reference, then the median of five votes."""
    d=((reference[allowed]-query)**2).sum(-1)
    best=d.min(1).argsort()[:5]
    vote=d.argmin(1)[best]
    return np.rint(np.median(ticks[allowed][best]-vote[:,None],axis=0)).astype(int)

def next_targets(mode,delta,budget=4):
    # A failure invalidates old anchors. Re-observe the current object/handle first.
    if mode!='continue':
        return []
    items=[(r,int(t)) for r,t in zip(ROLES,delta) if 1<=t<=50]
    return items[:budget]

def monitor(w,open_cmd):
    """Causal except the already proposed jaw commands from this chunk. No episode id or score."""
    start=w[0,:6].reshape(2,3)
    ff=FirstFault(start[0])
    events={}; closed_y=None; opened=False
    f=facts(w)
    for t in range(1,len(w)):
        a=w[t]; xyz=a[:6].reshape(2,3); obj,goal=xyz
        state=dict(left_gripper=a[12],right_gripper=a[13],right_tcp_pose=a[9:12])
        if a[13]<.1 and closed_y is None: closed_y=a[10]
        opened=opened or f['travel'][t]>=OPEN_TRAVEL_M
        if pull_alert(start[1,1],opened,xyz,state,a[17:19],closed_y):
            events.setdefault('empty_pull',t)
        event=ff.update(t,obj,goal,a[6:9],a[12],f['held'][t])
        if event and event[1] in ('pushed','empty_lift'):
            events.setdefault('first_fault',t)
        jaw=open_cmd[t:t+min(6,(-t)%50)]
        if len(jaw):
            remaining=np.zeros((len(jaw),7))
            remaining[:,6]=jaw
            if placement(obj,goal,a[6:9],start,a[12],f['held'][t],remaining)=='align':
                events.setdefault('old_align',t)
        if t==100 and f['dist'][t]>.05:
            events['xy100']=t
            events['edge_grip' if f['held'][t] else 'missed_grip']=t
        # After a closed-gripper approach, missing the object is already actionable before a lift.
        if t>=70 and t<=100 and np.all(w[t-3:t+1,12]<.2) and not f['held'][t-3:t+1].any():
            if f['dist'][t]>.05:events.setdefault('retry_grasp',t)
        if t>=100 and t<=200 and not f['held'][t-3:t+1].any() and f['dist'][t]>.05:
            events.setdefault('retry_grasp',t)
        if opened and f['travel'][t]<.075 and f['held'][t] and a[12]<.2:
            events.setdefault('reclosed',t)
        if t>=200 and t<len(open_cmd) and open_cmd[t]>.05 and 'proposal' not in events:
            events['proposal']=t
            if f['goal'][t]>.06:
                events['wide']=t
                if f['held'][t] and f['travel'][t]>=OPEN_TRAVEL_M:
                    events['realign']=t
                elif not f['held'][max(t-3,0):t+1].any():events['lost']=t
                elif f['travel'][t]<OPEN_TRAVEL_M:events['check_drawer']=t
        if t>=200 and f['held'][t] and f['lift'][t]>.025 and a[12]<.2:
            if f['travel'][t]<OPEN_TRAVEL_M and f['handle'][t]>.05 and not f['gripped'][t]:
                events.setdefault('check_pull',t)
    return events

def preview(w):
    """Same first two 50-action CPU preview predicates, evaluated on a faithful replay."""
    for start in (0,50):
        end=start+51
        t,kind=classify(w[:end,:3],w[1:end,17],w[1:end,12],start)
        if kind is not None:return {kind:int(t)}
    return {}

def carry_preview(w,jaw):
    """Separate CPU lookahead for one currently proposed chunk, nothing beyond that proposal."""
    out={}
    for start in (200,250):
        if len(w)<=start+1:break
        a=w[start]
        if a[17]!=3 or a[12]>=.5 or w[0,4]-a[4]<OPEN_TRAVEL_M:continue
        seq=w[:start+51]
        # A reclosure can start during lift. Preview immediately, intervene only
        # when the actual live state is ready for the carry controller.
        close=np.flatnonzero(w[0,4]-seq[start+1:,4]<.075)
        if len(close):out.setdefault('closing_ahead',start)
        if not carrying(w[0,4]-a[4],a[2]-w[0,2]):continue
        # Do not use the final outcome of the rollout as a signal.
        alert=carry_risk(seq[:,:6].reshape(-1,2,3),start,jaw[start:len(seq)-1],False)
        if alert:
            out['preview_'+alert[0]]=alert[1]
        bad=np.flatnonzero((seq[start+1:,17]!=3) & (seq[start+1:,12]<.2) &
            (a[2]-seq[start+1:,2]>.06))
        if len(bad):out.setdefault('drop_ahead',start)
        if alert and alert[0]=='release' and start==alert[1] and a[12]>.02:
            out['release_ahead']=start
    return out

def choose(e):
    keys=('fall','sweep','retry_grasp','first_fault','edge_grip','missed_grip',
          'empty_pull','closing_ahead','drop_ahead','release_ahead','reclosed',
          'realign','check_drawer','lost')
    return min((r for r in keys if r in e),key=e.get,default='continue')

def route(mode):
    # This selects a semantic request. Never reuse stale poses or timestamps for a retry.
    if mode in ('fall','sweep'): return 'retreat_then_observe'
    if mode in ('retry_grasp','first_fault','missed_grip','lost'): return 'locate_object_and_regrasp'
    if mode=='edge_grip': return 'check_grasp_before_opening'
    if mode in ('empty_pull','reclosed','check_drawer'): return 'locate_handle_and_reopen'
    if mode=='closing_ahead':return 'support_drawer_then_carry_when_raised'
    if mode=='drop_ahead': return 'replan_carry'
    if mode=='release_ahead':return 'revise_release'
    if mode=='realign': return 'align_then_release'
    if mode!='continue':raise ValueError(mode)
    return mode

def raw_events(q,w):
    # Use common, observable endpoints for the timing score, including crossing 12.5 cm.
    def first(c,after):
        seen=np.flatnonzero(c[after:])
        return int(seen[0]+after) if len(seen) else -1
    return [first(q[:,13]<=.05,70),first(w[0,4]-w[:,4]>=OPEN_TRAVEL_M,1),first(q[:,6]>.05,201)]

def observations(v,a,logged):
    bits=np.frombuffer(bytes.fromhex(logged['contacts']),dtype=np.uint8)
    org=np.array(v['origin']).ravel()
    opening=np.r_[org,v['tcp']['left'],v['tcp']['right'],v['q'][6],v['q'][13]]
    data=np.vstack([opening,a[:len(bits),1:15]]).astype(float)
    bar=logged['handle']+(data[:,3:6]-org[3:])
    w=np.c_[data,bar,np.r_[0,bits%4],np.r_[0,bits//4]]
    q=np.vstack([v['q'],a[:len(bits),15:29]])
    return q,w

def audit(directory):
    h=Path(__file__).resolve().parent
    z=np.load(directory/'track137.npz')
    meta=json.loads(str(z['meta']))
    contact=json.loads((directory/'contacts139.json').read_bytes())
    raw=np.load(directory/'raw139.npz')
    experts=np.load(directory/'teacher139.npz')
    labels=json.loads((h/'label114.json').read_bytes())['events']
    pairs=json.loads((h/'paired136.json').read_bytes())['rows']
    match={r['episode']:r['seed'] for r in pairs}
    te=[]; tick=[]; seed=[]
    for key in sorted(experts.files,key=int):
        i=int(key)
        s=experts[key].astype(float)
        q=z['e'+key][:len(s)].astype(float)
        ts=raw_events(q,s)
        assert min(ts)>0
        te.append(signature(q,s)[:245])
        tick.append(np.r_[ts,marks(labels[i]['spans'])])
        seed.append(match[i])
    te,tick,seed=map(np.asarray,(te,tick,seed))
    details={}; guards={}; cues=[]
    for key,log in contact.items():
        v=meta[key]
        q,w=observations(v,z[key],log)
        jaw=raw[key]
        q[:,6]=np.r_[v['q'][6],jaw[:len(q)-1]]
        events=monitor(w,jaw[:len(w)-1])
        events.update(preview(w))
        events.update(carry_preview(w,jaw))
        mode=choose(events)
        # All forecasts use only the observation prefix. The suffix is used for scoring.
        options=(seed!=int(key.split('_')[0]))
        predicted=[]; actual=raw_events(q,w)
        for j,t in enumerate((100,150,200)):
            sig=signature(q[:t+1],w[:t+1])[-1]
            estimate_full=estimate(te,sig,tick,options)
            estimate_q=estimate(te[:,:,:24],sig[:24],tick,options)
            predicted.append([actual[j],int(t+estimate_q[j]),int(t+estimate_full[j])])
            if t==100:
                alarm=choose({r:k for r,k in events.items() if k<=t})
                cues.append(dict(key=key,held=bool(w[t,17]==3),mode=route(alarm),
                    old=any(100<e[0]<=150 and e[1]=='align' for e in v['goals']),
                    new=next_targets(alarm,estimate_full[3:])))
        f=facts(w)
        t=events.get('proposal',min(len(w)-1,250))
        details[key]=dict(win=v['win'],route=route(mode),first=mode,alerts=events,mae=predicted,
            at100=[round(f['dist'][100]*1000,1),int(w[100,17]),round(f['handle'][100]*1000,1)],
            before_open=[int(t),int(w[t,17]),round(f['goal'][t]*1000,1),round(f['travel'][t]*1000,1)])
    for k in (0,4):
        rows=[v for key,v in details.items() if key.endswith('_'+str(k))]
        def count(pred):
            return [sum(bool(pred(r)) for r in rows if r['win']==which) for which in (False,True)]
        old=('fall','sweep','first_fault','old_align','empty_pull')
        table={r:count(lambda d:r in d['alerts']) for r in sorted(set.union(*(set(r['alerts'])for r in rows)))}
        table.update(legacy_with_preview=count(lambda d:any(r in d['alerts'] for r in (*old,'preview_carry','preview_release'))),legacy_any=count(lambda d:any(r in d['alerts'] for r in old)),
                     two_checks=count(lambda d:any(r in d['alerts'] for r in ('xy100','wide'))),
                     routed=count(lambda d:d['route']!='continue'))
        tim={}
        for j,(name,after) in enumerate(zip(('right_closes','drawer_open','left_starts_release'),(100,150,200))):
            a=np.array([r['mae'][j] for r in rows if r['mae'][j][0]>after])
            tim[name]=dict(n=len(a),mae=np.abs(a[:,1:]-a[:,:1]).mean(0).round(2).tolist(),
                           within3=(np.abs(a[:,1:]-a[:,:1])<=3).sum(0).tolist())
        guards[k]=dict(n=len(rows),counts=table,timing=tim,missed=[kk for kk,v in details.items()
            if kk.endswith('_'+str(k)) and not v['win'] and v['route']=='continue'])
    m=np.array([r['wrist_deg'] for r in pairs])
    werr=abs(m[:,1:]-m[:,:1])
    return dict(n_ref=len(seed),n_trials=len(details),ticks=sum(len(a['contacts'])//2 for a in contact.values()),
            max_error=max(a['max_error'] for a in contact.values()),bar_error=max(a['bar_error'] for a in contact.values()),
            wrist=dict(order=['model','function'],med_p90_max=np.percentile(werr,[50,90,100],axis=0).round(2).tolist(),
                    over30=(werr>30).sum(0).tolist()),
            alerts_order=['failed','successful'],timing_order=['action','physical'],groups=guards,
            edge_contacts=sum('edge_grip' in r['alerts'] for r in details.values()),
            changed_modes={name:sum(r['route']==name for r in details.values()) for name in sorted(set(r['route'] for r in details.values()))},
            halted_align=sum(c['old'] and c['mode']!='continue' for c in cues),
            examples=[c for c in cues if c['key'] in ('553_4','61_0','0_4','1258_0')],
            failed={k:v for k,v in sorted(details.items()) if not v['win']},
            flagged_success={k:v for k,v in details.items() if v['win'] and v['route']!='continue'})

if __name__=='__main__':
    import sys
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,indent=1,default=lambda a:a.item()))
