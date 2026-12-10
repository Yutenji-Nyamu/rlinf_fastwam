"""Compare one production-size 12-scene process with and without three CPU TOPP workers."""
from concurrent.futures import ThreadPoolExecutor
from size_sort_replay_trial import wave,ROOT,BANK
from size_runtime import B
from size_official_cohort import read,save

def run():
    seeds=read(BANK)['seeds'][:12]
    with ThreadPoolExecutor(2) as ex:
        baseline=ex.submit(wave,5,1,True,seeds,'unit-v2-g5-local')
        proposed=ex.submit(wave,6,1,True,seeds,'unit-v2-g6-cpu3',3)
        a,b=baseline.result(),proposed.result()
    bad={s:[k for k in ('steps','success','state','actions','rgb') if x[k]!=b['episodes'][s][k]] for s,x in a['episodes'].items()}
    def compact(r):return {k:v for k,v in r.items() if k!='episodes'}
    out=dict(control=compact(a),candidate=compact(b),mismatches={k:v for k,v in bad.items() if v},seeds=seeds)
    stats=read(ROOT/'unit-v2-g6-cpu3/lane-0.json')['planner_stats']
    out['planner_stats']=stats
    out['gain']=1-b['seconds']/a['seconds']
    save(B/'public/size-sort-cpu-only-topp.json',out)
if __name__=='__main__':run()
