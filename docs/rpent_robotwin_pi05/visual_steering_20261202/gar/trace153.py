"""Pair the first network input; inspect only existing decisions. Reuse an immutable 44k snapshot."""
from pathlib import Path
import json,numpy as np,statistics as st
from collections import Counter
from read153 import H,S,lines,load,save
def detail():
    v=load(H/'read153-44000.json'); common=v['complete']
    spec=load(S/'runtime-global_step_44000/styles.json')
    def path(k,i):return S/'rollouts'/spec[str(k)]['label']/'formal/A'/f'seed-{i}'
    traces={};cases={};same={}
    for k in range(5,16):
        stats=Counter();why=Counter();route=Counter();keys=Counter()
        for i in common:
            a=path(k,i)
            row=v['rows'][str(k)][str(i)]
            traces_i=[]
            for e in lines(a/'reaction.jsonl'):
                d=e['decision'];t=e['start'];how=e['outcome'];stats[how]+=1
                if 'goals'in d and d['goals']:route[d['route']]+=1
                if how=='autonomous' and d.get('route')=='continue':continue
                att=[]
                for m in e['attempts']:
                    why[m['why']]+=1
                    z=m['metrics']
                    att.append([m['why'],z['open12'],z['retreat_mm'],z['contact_end'],z['distance_mm']])
                if how=='regenerated':keys[d['route']]+=1
                traces_i.append(dict(t=t,outcome=how,s=e.get('stop'),reason=d['reason'],route=d['route'],test=att,
                    targets=[[x['role'],x['slot']]for x in e['executed_goals']]))
            if traces_i:traces[f'{k}-{i}']=traces_i
            with np.load(a/'executed142.npz')as z:
                act=z['issued14'];left=z['left_tcp_xyz'];obj=z['object_xyz']
            seq=act[:50];j=seq[:,[0,1,2,3,4,5,7,8,9,10,11,12]]
            move=1000*np.linalg.norm(obj[:50,:2]-obj[0,:2],axis=1)
            gap=1000*np.linalg.norm(left-obj,axis=1)
            jaw=act[:,6]
            def first(mask):
                n=np.flatnonzero(mask)
                return int(n[0])+1 if len(n)else None
            speed=np.linalg.norm(np.diff(left[:50],axis=0),axis=1)*1000
            r=dict(close=first(jaw<.5),over6=first(move>60),close_cmd_min=round(float(jaw[:50].min()),4),
                 close_cmd_max=round(float(jaw[:50].max()),4),jump=round(float(np.max(abs(np.diff(j,axis=0))))*180/np.pi,2),
                 vmax=round(float(speed.max()),1),distance100=round(float(gap[99]),1),peak50=round(float(move.max()),1))
            if i in (0,65,70,306,53,8,1692,1895,1143):
                r['sample']=[[t,round(float(gap[t-1]),2),round(float(jaw[t-1]),3),round(float(move[t-1]),1)]for t in (10,14,15,16,17,18,20,25,30,35,40,45,50)]
            cases[f'{k}-{i}']=r
        same[k]=dict(outcome=stats,why=why,candidates=route,accepted=keys)
    checks={}
    for k in (6,7,8):
        verified={}
        for i in common:
            dirs=[path(c,i)for c in [9,k,k+4,k+7]]
            head=[next(lines(a/'chunks.jsonl'))for a in dirs]
            if not all(r['start']==0 and r['noise_seed']==head[0]['noise_seed']and r['instruction']==head[0]['instruction']and not r['gar']['goals'] for r in head):continue
            inputs=[]
            for a in dirs:
                with np.load(a/'input-0000.npz')as z:inputs.append({key:z[key] for key in ('model_head','wrists','state','actions')})
            if any(not np.array_equal(r[key],inputs[0][key]) for r in inputs[1:] for key in ('model_head','wrists','state')):continue
            u,c,mid,top=[r['actions'][:,:14].astype(float)for r in inputs]
            verified[i]=[round(float(np.abs(np.rad2deg((c-u)[:,:6])).mean()),5),
                float(np.abs(mid-(1.5*c-.5*u)).max()),float(np.abs(top-(2*c-u)).max())]
        checks[k]=verified
    out=dict(step=v['step'],common=common,cases=cases,traces=traces,counts=same,checks=checks)
    print(len(common),[(k,len(a),np.max(list(a.values()),axis=0).tolist())for k,a in checks.items()],flush=True)
    save(H/'trace153.json',out)
if __name__=='__main__':detail()
