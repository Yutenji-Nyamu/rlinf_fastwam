"""Use Dojo's formal FP32 policy on frozen inputs. Does not update or write weights."""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model


@torch.inference_mode()
def main(formal, route, folder, mode):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)

    def predict(head, wrists, state, prompts, key):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()

    if mode=="width":
        card=5 if route.name=="DE" else 6
        ids_seen=set()
        for rank in range(2 if card==5 else 4):
            case=formal/(f"native-g5-eval-p{rank}" if card==5 else f"native-g6-p{rank}")
            path=case/"initial-observation.npz"
            req=[json.loads(x) for x in (case/"requested-layouts.jsonl").read_text().splitlines()]
            req=[r for r in req if r["time"]<=path.stat().st_mtime+1]
            assert len(req)==1
            ids=req[0]["requested"]
            with np.load(path,allow_pickle=False) as data:
                pieces=[]
                for lo in range(0,len(ids),8):
                    hi=lo+8
                    pieces.append(predict(data["main_images"][lo:hi], data["wrist_images"][lo:hi],
                        data["states"][lo:hi], data["task_descriptions"][lo:hi].tolist(),ids[lo]))
                assert len(ids)==len(data["states"])
                assert not (ids_seen&set(ids))
                ids_seen.update(ids)
                act=np.concatenate(pieces)
                assert act.shape==(len(ids),50,14) and np.isfinite(act).all()
                np.savez(route/str(rank)/"tape.npz",actions=act,ids=ids)
        assert len(ids_seen)==(16 if card==5 else 8)
        return
    if mode in ("spatial","refine"):
        # Independent times from one layout, paired by time. Keep upstream
        # observations, prompts, action noise, batch and GRPO precision fixed.
        worker = route/"spatial/worker"
        info = json.loads((worker/"measurement.json").read_bytes())
        frame = np.load(worker/"observations.npz")
        renders = np.load(worker/("spatial-lod.npz" if mode=="refine" else "spatial.npz"))
        ticks = range(50,201,50)
        state = np.stack([frame[f"{t}_states"][0] for t in ticks])
        prompts = info["prompts"][:1]*4
        def act(h,w):
            wrists = np.stack([renders[side+"_"+w][1:] for side in ("left","right")],1)
            return predict(renders["head_"+h][1:],wrists,state,prompts,0)
        anchor = act("native","native")
        result = {}
        for h,w in [("native","native"),("repeat","native"),("repeat","repeat"),("raw","native"),("baked","native"),("baked","baked")]:
            if "repeat" in (h,w) and "head_repeat" not in renders: continue
            delta = act(h,w)-anchor
            arm = np.rad2deg(delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
            result[h+"_"+w] = dict(arm_rms_degrees=float(np.sqrt((arm**2).mean())),
                by_step=np.sqrt((arm**2).mean(axis=(1,2))).tolist(),
                jaw_mae=float(np.abs(delta[:,:,[6,13]]).mean()))
        if mode=="refine":
            for tag in ("depth","surface","rigid","warp","mixed","fixed","guard","soft","linear","wide","feather","nohistory","wideplate","nearplate","uv","tint","detail","leftuv","lefttint","leftdetail","gpu"):
                if "head_"+tag not in renders: continue
                for h,w in [(tag,"native"),("native",tag),(tag,tag)]:
                    delta=act(h,w)-anchor
                    arm=np.rad2deg(delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
                    result[h+"_"+w]=dict(arm_rms_degrees=float(np.sqrt((arm**2).mean())),
                        by_step=np.sqrt((arm**2).mean(axis=(1,2))).tolist(),
                        jaw_mae=float(np.abs(delta[:,:,[6,13]]).mean()))
            (worker/"refined-policy.json").write_text(json.dumps(result,indent=2))
            return
        if (worker/"spatial-lod.npz").is_file():
            renders = np.load(worker/"spatial-lod.npz")
            for w in ("native","baked"):
                delta = act("baked",w)-anchor
                arm = np.rad2deg(delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
                result["lod_"+w] = dict(arm_rms_degrees=float(np.sqrt((arm**2).mean())),
                    by_step=np.sqrt((arm**2).mean(axis=(1,2))).tolist(),
                    jaw_mae=float(np.abs(delta[:,:,[6,13]]).mean()))
        if (worker/"spatial-head.npy").is_file():
            h = np.load(worker/"spatial-head.npy")[1:]
            wrists = np.stack([renders[side+"_native"][1:] for side in ("left","right")],1)
            delta = predict(h,wrists,state,prompts,0)-anchor
            arm = np.rad2deg(delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]])
            result["cached_native"] = dict(arm_rms_degrees=float(np.sqrt((arm**2).mean())),
                 by_step=np.sqrt((arm**2).mean(axis=(1,2))).tolist(),
                 jaw_mae=float(np.abs(delta[:,:,[6,13]]).mean()))
        (worker/"spatial-policy.json").write_text(json.dumps(result,indent=2))
        return

    if mode == "tape":
        # Observations only. Historical reset probes used unrelated tiled actions.
        rows = []
        for layout in (102,106):
            with np.load(folder/f"layout-{layout}.npz",allow_pickle=False) as data:
                prompts = data["task_descriptions"].tolist()
                rows.append(predict(data["head"], data["wrists"], data["state"], prompts, layout))
        actions = np.concatenate(rows)
        assert actions.shape == (16,50,14) and np.isfinite(actions).all()
        np.save(route/"actions.npy",actions)
        return

    def load(case):
        info = json.loads((case/"worker/measurement.json").read_bytes())
        with np.load(case/"worker/observations.npz", allow_pickle=False) as obs:
            return info, {k:v for k,v in obs.items() if k.startswith("0_")}

    ref, x = load(route/"ref")
    groups = [(slice(0,8),102), (slice(8,16),106)] if ref["route"]=="DG" else [(slice(None),0)]
    def predict_fixed(data):
        return np.concatenate([predict(data["0_main_images"][s], data["0_wrist_images"][s],
            x["0_states"][s], ref["prompts"][s], key) for s,key in groups])
    anchor = predict_fixed(x)
    out = {}
    for case in sorted(route.iterdir()):
        if case.name=="ref" or not (case/"worker/measurement.json").is_file():
            continue
        meta, other = load(case)
        assert meta["ids"]==ref["ids"] and meta["prompts"]==ref["prompts"]
        delta = predict_fixed(other)-anchor
        arm = delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
        out[case.name] = dict(arm_rms_degrees=float(np.rad2deg(np.sqrt(np.mean(arm**2)))),
                              jaw_mae=float(np.mean(np.abs(delta[:,:,[6,13]]))))
    (route/"fixed-state-policy.json").write_text(json.dumps(out))


if __name__=="__main__":
    main(*(Path(s) for s in sys.argv[1:4]),sys.argv[4])
