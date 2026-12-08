"""Build object-level routing spans from the official dataset; compare native release and visual support."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
from size_native_rgb import native_rgb
from size_runtime import B, OUT
sys.path.insert(0, str(B/"inference"))
from size_slot_routes import OBJECTS, SortingSlots, official_slot, release_edge


def block(subtask):
    words = subtask.lower().split("_")
    return next((b for b,w in zip(OBJECTS, ("small","medium","large")) if w in words), None)


def load_frame(dataset, i):
    return cv2.cvtColor(native_rgb(dataset[i]), cv2.COLOR_RGB2BGR)


def pixel(xyz, k, e):
    coords = k @ (e[:3,:3] @ xyz + e[:3,3])
    return np.rint(coords[:2]/coords[2]).astype(int)


def unproject(uv, z, k, e):
    center = -e[:3,:3].T @ e[:3,3]
    ray = e[:3,:3].T @ np.linalg.solve(k, np.r_[uv,1.])
    return center + (z-center[2])/ray[2] * ray


def visible_center(rgb, background, uv, tints, radius):
    h,w = rgb.shape[:2]
    x,y = uv
    x0,y0 = max(0,x-radius),max(0,y-radius)
    roi = rgb[y0:min(h,y+radius+1), x0:min(w,x+radius+1)]
    if not roi.size:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(float)
    ref = cv2.cvtColor(background[y0:y0+roi.shape[0],x0:x0+roi.shape[1]], cv2.COLOR_BGR2LAB).astype(float)
    difference = np.min([np.linalg.norm((lab-tint)*[.55,1,1],axis=2) for tint in tints],axis=0)
    changed = np.linalg.norm(lab-ref,axis=2) > 10
    ok = ((difference < 14) & changed).astype("uint8")
    count, _, stats, centers = cv2.connectedComponentsWithStats(ok)
    choices = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA] >= max(15,radius**2*.12)]
    if not choices:
        return None
    i = min(choices, key=lambda j: np.linalg.norm(centers[j]+[x0,y0]-uv))
    return centers[i]+[x0,y0]


def evaluate(ep, raw, marked, native, row):
    suffix = f"episode_{ep:06}"
    native_idx = np.load(marked/"geometry"/f"{suffix}.npz")
    indices = native_idx["canonical_native_indices"]
    cam = native["observation/head_camera"]
    k,e = cam["intrinsic_cv"][0], cam["extrinsic_cv"][0]
    q = np.array(pq.read_table(raw/f"data/chunk-000/{suffix}.parquet", columns=["observation.state"]).column(0).to_pylist())
    ann = json.loads((marked/"annotations"/f"{suffix}.json").read_bytes())
    objects, tags, semantic_bounds = [], {}, []
    for a in ann["segments"]:
        name = block(a["subtask_id"])
        if name is None:
            continue
        if not objects or name != objects[-1]:
            objects.append(name)
            semantic_bounds.append(a["start_frame"])
        for evt in a.get("verified_events", []):
            tags[name,evt["kind"]] = (evt["native_frame"], evt["arm"])
    if set(objects) != set(OBJECTS) or len(objects)!=3:
        raise ValueError((ep, objects))
    look = load_frame(cam["rgb"],0)
    policy = SortingSlots(objects)
    evidence, spans, previous = [], [], 0
    native_frames = cam["rgb"]
    for i,name in enumerate(objects):
        grasp,arm = tags[name,"grasp"]
        release,release_arm = tags[name,"release"]
        if arm != release_arm:
            raise ValueError((ep,name,"unhandled change of hand"))
        col = 6 if arm == "left" else 13
        opens = [j for j in range(1,len(q)) if release_edge(q[j-1,col],q[j,col])]
        idx = int(np.argmin(abs(indices-release)))
        edge = min(opens, key=lambda f:abs(idx-f))
        tcp = native_idx[arm+"_tcp"]
        ztop = {"large":.804,"middle":.792,"small":.780}[name]
        start = pixel(np.r_[tcp[grasp,:2],ztop],k,e)
        target = pixel(np.r_[tcp[release,:2],ztop],k,e)
        color = cv2.cvtColor(look, cv2.COLOR_BGR2LAB)
        x,y=start
        # A pale cube's top matches the white table; its side is visible below the top.
        # Require a change from the same camera at reset before accepting any matching surface.
        dy={"large":9,"middle":7,"small":6}[name]
        sampled_tints = []
        for dx,off in ((0,0),(-3,dy),(3,dy),(0,2*dy)):
            px,py=x+dx,y+off
            patch=color[max(0,py-2):max(0,py+3),max(0,px-2):max(0,px+3)]
            if patch.size:
                tint=np.median(patch,axis=(0,1))
                sampled_tints.append(tint)
        tints = [v for v in sampled_tints if v[0]<238 or np.linalg.norm(v[1:]-128)>5]
        if not tints and sampled_tints:
            # For a nearly white cube the shaded face may be the only usable sample.
            # The same-pixel reset difference still excludes the unchanged white table.
            tints = [min(sampled_tints, key=lambda v: v[0])]
        policy.released(name,edge)
        confirmed = None
        stop = int(np.searchsorted(indices,tags[objects[i+1],"grasp"][0])) if i<2 else len(indices)
        for f in range(edge+3, min(stop,edge+76), 3):
            center = visible_center(load_frame(native_frames,int(indices[f])),look,target,tints,
                                    {"large":22,"middle":17,"small":13}[name]) if tints else None
            pos = unproject(center, ztop, k, e) if center is not None else None
            if policy.observe_placement(f,name,pos,pos is not None and q[f,col]>.5,official_slot(name,pos)):
                confirmed=f
                spans.append(dict(object=name, start=previous, stop=f, arm=arm))
                previous=f
                break
        evidence.append(dict(object=name,arm=arm,grasp_native=int(grasp),release_native=int(release),
                             open_frame=edge, event_delta=edge-idx, visual_confirm=confirmed,
                             tcp_release_xy=tcp[release,:2].round(4).tolist()))
    # There are two internal changes of object. The final segment may end at the
    # accepted demonstration's terminal frame when the gripper obscures its last release.
    confirmed_blocks = len(spans)
    final_native = (confirmed_blocks == 2 and policy.active == objects[-1] and
                    all(v["event_delta"] == 0 for v in evidence))
    if final_native:
        spans.append(dict(object=objects[-1], start=previous, stop=len(q),
                          arm=evidence[-1]["arm"], terminal="official_success"))
        previous = len(q)
    all_valid = len(spans)==3
    return dict(episode=ep,frames=len(q),order=objects,expert_boundaries=semantic_bounds,
                physical_events=evidence,visual_spans=spans,accepted=all_valid,
                tail=[previous,len(q)] if all_valid else None,
                source_action_sha256=row["action_sha256"], native_terminal_fallback=final_native,
                native_rgb_wh=list(look.shape[:2][::-1]),camera_K=k.tolist(),camera_E=e.tolist())


def main():
    marked=OUT/"marked"
    manifest=json.loads((marked/"source_manifest.json").read_bytes())
    src=next(i for i in manifest["sources"] if i["name"]=="blocks_ranking_size")
    raw=Path(src["canonical_root"])
    rows=[json.loads(x) for x in (marked/"episodes_manifest.jsonl").read_text().splitlines()]
    episodes=[]
    with zipfile.ZipFile(src["native_archive"]) as archive:
        for row in rows:
            ep=row["episode_index"]
            with h5py.File(BytesIO(archive.read(src["native_file_template"].format(episode_index=ep)))) as native:
                episodes.append(evaluate(ep,raw,marked,native,row))
    bank=json.loads((OUT/"evaluation96/seeds-formal-sorting.json").read_bytes())["seeds"]
    origin=OUT/"evaluation96/base/formal/A"
    configs=[json.loads((origin/f"seed-{i}"/"initial.json").read_bytes()) for i in bank]
    ks=np.array([ep["camera_K"] for ep in episodes])
    es=np.array([ep["camera_E"] for ep in episodes])
    calib=configs[0]["camera"]
    for ep in episodes:
        del ep["camera_K"],ep["camera_E"]
    sample=np.load(origin/f"seed-{bank[0]}"/"input-0000.npz")
    phases=[e for row in episodes for e in row["physical_events"]]
    stable=[e["visual_confirm"]-e["open_frame"] for e in phases if e["visual_confirm"] is not None]
    third_err=[abs(ep["expert_boundaries"][i]-round(ep["frames"]*i/3)) for ep in episodes for i in (1,2)]
    all_text=[json.loads(x)["tasks"][0] for x in (raw/"meta/episodes.jsonl").read_text().splitlines()]
    status=dict(episodes=len(episodes),frames=sum(r["frames"] for r in episodes),objects=len(phases),
                orders=dict(Counter("-".join(r["order"]) for r in episodes)),
                release_deltas=dict(Counter(e["event_delta"] for e in phases)),admitted=sum(r["accepted"] for r in episodes),
                supported=len(stable), internal_visual_boundaries=sum(e["visual_confirm"] is not None
                     for r in episodes for e in r["physical_events"][:2]),
                final_native_fallbacks=[r["episode"] for r in episodes if r["native_terminal_fallback"]],
                confirmation_delay_p50=float(np.median(stable)) if stable else None,
                blind_thirds_boundary_error_median=float(np.median(third_err)),blind_thirds_max=max(third_err),
                audit_last_ten=sum(r["accepted"] for r in episodes[-10:]), unit="canonical pre-action frame; half-open spans")
    distribution=dict(official_source=src["provenance"],raw_training_camera_wh=src["canonical_image_size_wh"],
                      native_training_camera_wh=episodes[0]["native_rgb_wh"],
                      eval_camera_wh=[calib["width"],calib["height"]],eval_model_rpc_head_hw=list(sample["model_head"].shape[:2]),
                      train_tasks=len(set(all_text)),eval_tasks=len({c["goal"] for c in configs}),
                      eval_seeds=bank,exact_eval_phrase_in_training=configs[0]["goal"] in all_text,
                      max_K_difference=float(np.max(abs(ks-np.asarray(calib["intrinsic_K"])))),
                      max_E_difference=float(np.max(abs(es-np.asarray(calib["extrinsic_cv"])[:3]))))
    result=dict(summary=status,distribution=distribution,episodes=episodes)
    (OUT/"size-official-subtasks.json").write_text(json.dumps(result,indent=2))
    # Views reference the existing raw and marked roots; no extra copy of the RGB.
    targets = {}
    for name in OBJECTS:
        targets[name] = {key: [] for key in ("raw","marked")}
    offsets = [0, *np.cumsum([r["frames"] for r in episodes]).tolist()]
    for ep in episodes:
        if not ep["accepted"]:
            continue
        for part in ep["visual_spans"]:
            name = part["object"]
            for key,root in (("raw",raw),("marked",marked)):
                spans = [[part["start"],part["stop"]]]
                if key == "marked":
                    label = json.loads((marked/"annotations"/f"episode_{ep['episode']:06}.json").read_bytes())
                    # Keep mark/instruction windows associated with THIS cube and phase.
                    spans = [[max(part["start"],s["start_frame"]),min(part["stop"],s["end_frame"]+1)]
                             for s in label["segments"] if block(s["subtask_id"])==name]
                    spans = [[a,b] for a,b in spans if b>a]
                if spans:
                    targets[name][key].append(dict(scene=f"official-{ep['episode']}",root=str(root),
                                                   offset=offsets[ep["episode"]],spans=spans))
    (OUT/"size-subtask-pools.json").write_text(json.dumps(dict(objects=targets,clip_horizon=True),indent=2))
    print(json.dumps(status),flush=True)


if __name__=="__main__":
    main()
