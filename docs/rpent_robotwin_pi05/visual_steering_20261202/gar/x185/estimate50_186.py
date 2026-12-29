"""Five tasks x 48. Forecast scenarios from native X throughput and historical GAR lengths."""
from pathlib import Path
import json, statistics, time, math
H=Path(__file__).resolve().parents[2]/'handoff182'
read=lambda p:json.loads(p.read_bytes())
def estimate():
    panel=read(H/'mid182/panel.json')
    samples=[]
    # Include native warm-up and tail. The scan trial added a separate OOM stress
    # run. Use the completed production waves only (see turn186.md).
    for t,wall in enumerate([1664,2109,1909,2306,1846]):
        n=H/'native186/scores'/str(t)
        task=read(n/'native.json')['task']
        seeds=[str(r['seed'])for r in read(n/'native.json')['cases']]
        assert len(seeds)==len(set(seeds))==48
        xs=[read(n/'5'/s/'result.json')for s in seeds]
        old=panel[task]
        count=sum(r['steps']for r in xs)
        x=sum(r['execution_s']for r in xs)
        original=sum(r['wall']for r in xs)
        frac=x/original
        assert 0<frac<1
        steps=[sum(old[mode][s]['steps']for s in seeds)for mode in ['autonomous','reactive']]
        # Treat non-execution cost as fixed per episode, even if there are fewer requests.
        core=wall*(2*(1-frac)+sum(steps)/count*frac)
        samples.append(dict(task=task,wall=wall,x_steps=count,execution_share=frac,
            hint_steps=steps,projected_at12=core,projected_with_native_lengths=2*wall))
    scenarios=[]
    for lanes in (12,16,18,20,22):
        for length in ('hint','native'):
            key='projected_at12' if length=='hint' else 'projected_with_native_lengths'
            estimates=[x[key] for x in samples]
            sec=sum(estimates)*12/lanes
            # First 12 paired scenes retained; no repeated rollouts in the next wave.
            sec+=estimates[0]*.25*(1-12/lanes)
            scenarios.append(dict(lanes=lanes,length=length,core_minutes=round(sec/60,1),
                core_plus20pct=round(sec/50,1),five_modes_rough_minutes=round((sec+sum(estimates)*1.5*12/lanes)/60,1)))
    return dict(rows=samples,scenarios=scenarios)
if __name__=='__main__':print(json.dumps(estimate()))
