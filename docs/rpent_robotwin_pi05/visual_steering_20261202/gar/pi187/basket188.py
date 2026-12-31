"""Compare first-draft evidence to what actually happened without touching the draft."""
from trackdraft188 import np,json,W,M,V
def run():
    out=[]
    for task,s,p,f,a,*_ in json.loads((M/'paired-report.json').read_bytes())['rows']:
        if task!=2:continue
        k=f'2-{s}-pi'
        d=V/'ten-mid-gar187-five-50000'/k
        h=json.loads((d/'result.json').read_bytes())['history']
        orig=np.load(d/'frame-000.npy')
        with np.load(M/f'autonomous/2/5/{s}/tape.npz')as z:
            states=z['states'];world=z['world']
            delta=float(np.max(np.abs(z['proposal'][0]-orig)))
            command_delta=float(np.max(np.abs(z['commands'][:min(len(states)-1,160)]-orig[:min(len(states)-1,160)])))
        # Before basket lift. Pick whichever hand closes first on the can.
        starts=[np.flatnonzero(orig[:,i]<.5) for i in (6,13)]
        start,side=min([(int(q[0])+1,j)for j,q in enumerate(starts) if len(q)],default=(0,-1))
        if side<0:continue
        end=np.flatnonzero(orig[start:,6+7*side]>=.5)
        end=min((int(end[0])+start+1) if len(end) else 160,len(states)-1)
        if end<=start:continue
        xyz=states[:,26+7*side:29+7*side]
        lift=world[:,0,2]-world[0,0,2]
        gap=np.linalg.norm(world[:,0]-xyz,axis=-1)
        top=start+int(xyz[start:end,2].argmax())
        at=min(80,end,len(xyz)-1)
        out.append(dict(seed=s,orig=bool(p),astra=bool(a),rule=bool(f),hand=side,start=start,end=end,
            first_approved=h[0]['answer']['decision']=='accept',first_edit=any(not b['start']and b['answer']['decision']=='edit'for b in h),
            delta=round(delta,7),commands=round(command_delta,7),top=top,z=round(float(xyz[top,2]),3),
            horizontal80=round(float(np.linalg.norm(xyz[at,:2]-xyz[start,:2])*1000),1),
            up80=round(float(xyz[at,2]-xyz[start,2])*1000,1),
            gap_mm=round(float(gap[top]*1000),1),can_up_mm=round(float(lift[top]*1000),1)))
    (W/'basket188.json').write_text(json.dumps(out))
    print(len(out),max(r['delta']for r in out),max(r['commands']for r in out))
if __name__=='__main__':run()
