"""Condense paired planning receipts and count the matched intervals.
python eedeep186report.py CASE_DIR [TRAIN_LOG START_STEP]
"""
import ast, json, statistics, sys
from pathlib import Path


def percentile(seq,p):
    seq=sorted(seq)
    x=p*(len(seq)-1)
    i=int(x)
    return round(seq[i]+(x-i)*(seq[min(i+1,len(seq)-1)]-seq[i]),6)


def describe(rows):
    if not rows:return {}
    a,b=([r[k] for r in rows]for k in ('base','fast'))
    rate=[1-y/x for x,y in zip(a,b)]
    qs=[.1,.5,.9]
    return dict(n=len(a),equal=sum(r['same']for r in rows),faster=sum(z>0 for z in rate),
                base_s=round(sum(a),6),candidate_s=round(sum(b),6),saving=round(1-sum(b)/sum(a),6),
                base_p10_50_90_s=[percentile(a,k)for k in qs],candidate_p10_50_90_s=[percentile(b,k)for k in qs],
                paired_saving_p10_50_90=[percentile(rate,k)for k in qs])


def audit(root,train=None,start=0,end=None):
    rows=list(map(json.loads,(root/'paired.jsonl').read_text().splitlines()))
    endstep=rows[-1]['step']
    result=json.loads((root/'paired.json').read_text())if (root/'paired.json').exists()else{}
    out=dict(result=result,all=describe(rows),left=describe([r for r in rows if r['side']=='left']),
          right=describe([r for r in rows if r['side']=='right']),base_first=describe([r for r in rows if not r['reverse']]),
          candidate_first=describe([r for r in rows if r['reverse']]),stages=[
              dict(first=a,last=b,**describe([r for r in rows if a<=r['step']<=b]))
              for a,b in [(4,20),(21,100),(101,165),(166,endstep)] if a<=endstep],
          same_input_conflicts=[r for r in rows if not r['same'] or not r.get('state_equal',True) or not r.get('repeat',True)],
          per_arm_columns=['step','side','base_us','candidate_us','exact'],
          per_arm=[[r['step'],r['side'][0],round(1e6*r['base']),round(1e6*r['fast']),int(r['same'])]for r in rows])
    if train:
        records=[]
        for line in train.read_text(errors='replace').splitlines():
            if not line.startswith('x185 0 {'):continue
            r=ast.literal_eval(line[line.index('{'):])
            if r['step']>=start-100 and (not end or r['step']<=end):
                records.append((r['step'],r['elapsed']))
        out['training_seconds_per_update']=[[b[0],round((b[1]-a[1])/(b[0]-a[0]),4)]for a,b in zip(records,records[1:])if b[0]>a[0]]
    return out

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])if len(sys.argv)>2 else None,int(sys.argv[3])if len(sys.argv)>3 else 0,int(sys.argv[4])if len(sys.argv)>4 else None)))
