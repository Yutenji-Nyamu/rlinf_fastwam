from switch155 import B,G,M,read,write
import sys
from pathlib import Path
H=G/'handoff160'
def make(h,w):
    p=h/'train142.py';s=p.read_text()
    src=s.replace("VisualSteeringProbe158_","VisualSteeringSftProbe160_")
    old="    driver.write_bytes((TRAIN/driver.name).read_bytes())"
    if w==64 and old in src:
        policy='    expected_batch = 16 if args.config_name == "sidney_visual_acceptance" else 32'
        scoped="""    if args.config_name == "size_ranking" and namespace in ("VisualSteeringSftProbe160_64_12","VisualSteeringSftProbe160_64_6","VisualSteeringSft159_64_12","VisualSteeringSft159_64_6"):
        assert cfg.actor.micro_batch_size==32 and cfg.actor.global_batch_size==64
        expected_batch=64"""
        assert (B/'training/acceptance_driver.py').read_text().count(policy)==1
        src=src.replace(old,"    driver.write_text((TRAIN/driver.name).read_text().replace("+repr(policy)+","+repr(policy+'\n'+scoped)+"))")
    compile(src,p.name,'exec')
    if src!=s:write(p,src)
if __name__=='__main__'and sys.argv[1]=='start':
    q=read(G.parents[1]/'queue.json');assert q['stage']=='gar152_batch160'
    assert not (H/'retry').exists()
    for w,l in [(32,12),(64,12),(64,6)]:make(G/f'probe160-{w}-{l}',w)
    (H/'retry').touch(exist_ok=False)
    print('retry real input',flush=True)
