"""Production-width TG template. One native display per eight independent worlds."""
from sim_bench61 import s, ThreadPoolExecutor, time, Path, shutil, os, sys, here


def run(root):
    dest=root/"tg32"
    dest.mkdir()
    def one(rank):
        start=time.monotonic()
        out=dest/str(rank)/"case"
        out.mkdir(parents=True)
        shutil.copyfile(root.parent/f"accel59/width/TG/{rank}/group.npz",out.parent/"group.npz")
        env=s.environment(6)
        env.update(SIM_BENCH_TRACE="1",SIM_REPLAY_SHARD=str(rank),SIM_TWIN_TASK="put_object_cabinet")
        env['PYTHONPATH']+=os.pathsep+str(s.B/"ops")
        s.bound([s.AP,"-Bu",here/"sim_bench61.py",out,"display"],env,s.B/"rpent",out/"run.log",1050,6)
        took=time.monotonic()-start
        raw=s.read(out/'lane-0.json')
        old=s.read(root.parent/f"accel60/TG/ref/{rank}/case/lane-0.json")
        assert len(raw["episodes"])==len(old["episodes"])==8
        fields=("seed","member","goal","actions","steps","physics_ticks","checks","first_success_tick","state","scores","rgb","success")
        matches={k:sum(l.get(k)==r.get(k) for l,r in zip(raw["episodes"],old["episodes"])) for k in fields if k in old['episodes'][0]}
        r=dict(shard=rank,seed=raw["episodes"][0]["seed"],wall=took,elapsed=raw['seconds'],
               setup=raw["setup_seconds"],old_setup=old["setup_seconds"],old_elapsed=old["seconds"],matches=matches)
        s.save(out.parent/'times.json',r)
        return r
    t=time.monotonic()
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(one,range(4)))
    report=dict(total=time.monotonic()-t,rows=rows)
    s.save(dest/'report.json',report)
    print("TG32",report['total'],flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
