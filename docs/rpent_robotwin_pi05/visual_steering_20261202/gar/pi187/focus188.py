"""After the verdict, test the old contact requests against the same initial input and noise."""
import json,numpy as np
def check(client,observation,initial_req,d,original):
    from pack187 import pose,put
    if (d/'focus.json').exists():return
    source=d.parent.parent/'ten-mid-gar187-five-50000'/d.name
    prior=json.loads((source/'result.json').read_bytes())
    first=np.load(source/'frame-000.npy')
    delta=float(np.max(np.abs(first-original)))
    def predict(goals,ch):
        args=dict(phase='repair',budget=640,available=len(goals),goals=goals,channel=ch)
        req=dict(initial_req,gar=args)
        rep=client.predict(dict(observation,_collection_request=req))
        assert rep['request']==req and len(rep['action'])==160
        return np.asarray(rep['action'])
    compares=[]
    for j,h in enumerate(prior['history']):
        if h['start']!=0:break
        if h['answer']['decision']!='edit':continue
        goals=h['commit']['goals']
        if len(goals)<2:continue
        assert initial_req['noise_seed']==h['noise']
        full=None
        for e in h['answer']['edits']:
            if e['target']!='xyz':continue
            hand=int(e['arm']=='right');slot=e['slot']
            single=[v for v in goals if v['slot']==slot and v['offset']==7*hand]
            if len(single)!=1:continue
            if full is None:full=predict(goals,h['commit']['channel'])
            piece=predict(single,h['commit']['channel'])
            def gap(a):
                xy=pose(hand,a[slot-1].reshape(2,7)[hand])[0]
                return round(float(np.linalg.norm(xy-e['values'])*1000),3)
            compares.append([j+1,slot,hand,len(goals),gap(original),gap(piece),gap(full)])
    put(d/'focus.json',dict(first_max_delta=delta,points=compares))
