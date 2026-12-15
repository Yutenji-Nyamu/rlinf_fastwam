"""Identical layout 53, same eight original noise draws. Replace one camera group at a time."""
from sim_bench61 import s,sys,Path,np
from sim_trial_twin import SRC
from size_policy_service import SizePolicy,batched_pi05
def probe(root):
    group=root/"paired"
    seed=53
    native=SRC/f"seed-{seed}"
    init=s.read(native/"initial.json")
    obs=dict(np.load(native/"input-0000.npz"))
    tape=dict(np.load(group/"regular/group.npz"))
    worlds={tag:np.stack([np.load(group/tag/"case"/f"view{i}-0.npy") for i in range(8)]) for tag in ("regular","display")}
    service=SizePolicy(Path(init["checkpoint"]),Path(s.setting("--pi05-rlinf-repo")),0,8,0,group/"paired-inference.jsonl")
    def run(h,w):
        req=[dict(main_images=worlds[h][i,:1],wrist_images=worlds[w][i:i+1,1:],
            extra_view_images=None,states=obs["state"][None],task_descriptions=[init["goal"]],
            **{batched_pi05.REQUEST_KEY:dict(seed=seed,call=0,noise_seed=int(n))}) for i,n in enumerate(tape["noise"])]
        return np.stack([r["action"] for r in service._predict_group(req)])
    try:
        baseline=run('regular','regular')
        results={"tape_max_error":float(abs(baseline-tape["actions"]).max())}
        for tag,h,w in [('native','regular','regular'),('head','display','regular'),('wrists','regular','display'),('all','display','display')]:
            diff=run(h,w)-baseline
            arm=np.degrees(diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
            results[tag]=dict(rms_deg=float(np.mean(arm**2)**.5),jaw_mae=float(abs(diff[:,:,[6,13]]).mean()),identical=int(np.all(diff==0,axis=(1,2)).sum()))
        print(results,flush=True)
        s.save(group/"probe.json",results)
    finally:service.batches.close()

if __name__=="__main__":probe(Path(sys.argv[1]))
