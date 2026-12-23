"""Side-by-side closed-loop comparison, test ports and artifacts isolated from production."""
from pathlib import Path
import sys,subprocess,shutil,time,json,threading,os,socket
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
S=G/'style-selection152'
R=S/'runtime-global_step_44000'
sys.path[:0]=[str(G/'eval152'),str(B/'ops')]
if sys.argv[1]=='check':
    from run152 import PY,ENV
    sys.exit(subprocess.call([PY,'-Bu',__file__,'measure'],env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'),cwd=B))
from eval142 import bind
a,group=bind(B/'ops')
assert a.q.CARDS==(5,6)
cfg=group.load(R/'plan.json')
dest=S/('throughput154-'+str(time.time_ns()))
dest.mkdir()
print(dest.name)
def sample():
    while True:
        try:
            gpu=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True)
            ram=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
            with (dest/'host.jsonl').open('a') as f:f.write(json.dumps([time.time(),ram,[[float(x) for x in l.split(',')]for l in gpu.strip().splitlines()]])+'\n')
        except Exception as e:print(str(e)[:90])
        time.sleep(2)
threading.Thread(target=sample,daemon=True).start()
entries=cfg['entries'][:2]
seeds=[]
for lane in cfg['lanes']:
    ok=[s for (s,)in lane if all((Path(d['out'])/f'seed-{s}/result.json').is_file()and group.load(Path(d['out'])/f'seed-{s}/result.json')['native_success'] for d in entries)]
    seeds.append(ok[:2])
assert sum(map(len,seeds))==16
seedsum=[row[j]for j in range(2) for row in seeds]
for width in [16,8]:
    root=dest/f'width{width}'
    root.mkdir()
    port=63310+width
    for card in (5,6):
        with socket.socket()as sock:sock.bind(('127.0.0.1',port+card))
    new=[]
    for d in entries:
        k=d['budget']
        target=root/f'k{k}'
        target.mkdir()
        shutil.copyfile(R/f'k{k}/episode119.py',target/'episode119.py')
        out=root/'rollouts'/Path(d['out']).parents[1].name/'formal/A'
        out.mkdir(parents=True)
        new.append(dict(d,ref=d['out'],out=str(out)))
    c=dict(cfg,entries=new,lanes=[[[i]]for i in seedsum] if width==16 else [[[i]for i in row]for row in seeds],port=port)
    group.save(root/'plan.json',c)
    group.save(root/'styles.json',group.load(R/'styles.json'))
    print(width,time.time(),seeds)
    group.execute(root,c,str(B/'ops'))
    print(width,time.time(),group.load(root/'verified.json')['rollout_s'])
