"""Compute a disjoint range ahead of the coordinator. Only screen() selects from the ordered stream."""
import concurrent.futures,subprocess,sys,time
from collections import Counter
from cabinet_experiment import AP,B,TASK,LANG,DIR,SCREEN,environment,read,save
from pathlib import Path

def run(begin,end,lanes):
    seeds=list(range(begin,end))
    assert len(seeds)==len(set(seeds)) and min(seeds)>max(i["seed"] for i in read(LANG))
    assert not any((SCREEN/f"{s}.json").exists() for s in seeds)
    start=time.time()
    def part(i):
        port=5+i%2
        todo=seeds[i::lanes]
        with (DIR/f"extra-{begin}-{i}.log").open("ab") as stream:
            cmd=[AP,"-Bu",str(B/"ops/cabinet_experiment.py"),"screen",*map(str,todo)]
            return subprocess.run(cmd,cwd=B/"rpent",env=environment(port),stdout=stream,stderr=subprocess.STDOUT).returncode
    with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
        results=list(pool.map(part,range(lanes)))
    paths=[SCREEN/f"{s}.json" for s in seeds]
    report=dict(start=begin,end=end,workers=lanes,seconds=time.time()-start,results=results,
                outcomes=Counter(read(f)["status"] for f in paths if f.exists()))
    save(DIR/f"throughput-{begin}.json",report)
    print(report)

if __name__=="__main__":run(*map(int,sys.argv[1:]))
