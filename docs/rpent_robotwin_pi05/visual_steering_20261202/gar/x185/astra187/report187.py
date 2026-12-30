"""Snapshot. Archived scores only on complete exact accepts. Keep CPU probes separate from official GPU judgments."""
from pathlib import Path
from collections import Counter
import time,json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def overview():
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    bank=read(H/'bank.json')
    rows=[];free=[];first=[];probes=[]
    for m in bank:
        t,seed,side=m['t'],m['seed'],m['policy']
        key=f'{t}-{seed}-{side}'
        d=H/'reviews'/(key+'.json')
        pi=H.parent/'joint/scores/180000'
        x=H.parent/'poolplus186/full/x186/eval/step-050000/scores/autonomous'
        b=read((pi if side=='pi'else x)/f'{t}/5/{seed}/result.json')
        if d.exists():
            r=read(d)
            assert r['ckpt']==m['ckpt']==b['checkpoint']
            assert all(dec['input_sha']==m['frames'][i]['sha256']for i,dec in enumerate(r['decisions']))
            for dec in r['decisions']:dec.pop('usage',None)
            if r['status']=='accepted_recording':
                assert m['complete'] and len(m['frames'])==len(r['decisions'])and all(g['exact']for g in m['frames'])
                assert all(y['decision']=='accept' and not y['edits']for y in r['decisions'])
                r.update(recorded_success=b['success'],recorded_steps=b['steps'],recorded_stable=b.get('stable'))
            r.update(calls=len(r['decisions']),seconds=round(sum(v['seconds']for v in r['decisions']),3))
            rows.append(r)
        f=H/'v2/live'/key/'result.json'
        if f.exists():free.append(read(f))
        for p in sorted((H/'v2/spool').glob(key+'.*.answer')):
            decision=read(p)
            if p.with_suffix('.query').exists():
                context=read(p.with_suffix('.query'))
                if 'Executed 0 commands.'in context['plan'] and context['version']==1:
                    decision.pop('usage',None)
                    first.append(dict(key=key,**decision))
        if key in ['1-152-pi','1-152-x','0-816-pi']:
            source=H/'cpu'/key/'audit.json'
            files=sorted((H/'replay'/key).glob('*.json'))
            probes.append(dict(key=key,original_steps=b['steps'],original_success=b['success'],audit=read(source) if source.exists() else {},physics={p.stem:read(p)for p in files}))
    def stats(side):
        part=[r for r in rows if r['policy']==side]
        return dict(reviewed=len(part),decisions=sum(p['calls']for p in part),outcomes=Counter(p['status']for p in part),first=Counter(p['decisions'][0]['decision']for p in part),
            replays_ok=sum(v.get('recorded_success',False)for v in part),tasks=Counter(v['t']for v in part))
    return dict(server=now,pairs=len(bank)//2,identical_first_images=sum(bank[i]['frames'][0]['frame']==bank[i+1]['frames'][0]['frame']for i in range(0,len(bank),2)),
       v1={s:stats(s)for s in ['pi','x']},v1_receipts=rows,v1_cpu_probes=probes,v2_first=first,v2_live=free)
if __name__=='__main__':print(json.dumps(overview(),ensure_ascii=False))
