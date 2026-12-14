"""Audit SpatialRT using real Dojo USD link meshes, cameras and recorded poses.

Frame 0 is the only colour calibration view. Report frames 50..200 separately
from calibration. Wrist plates are oracle backgrounds and excluded from speedup.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import torch
from spatialrt.ops.splitspace import DynamicMeshRegistry, GBufferSplitSpaceSensor, SplitSpaceSensor, MAX_TILE_TRIS

TIMES = (0,50,100,150,200)


def pose(M):
    q = Rotation.from_matrix(M[...,:3,:3]).as_quat()
    return np.concatenate([M[...,:3,3],q[..., [3,0,1,2]]],axis=-1)


def camera(M):
    # Same OpenGL convention as SplitSpaceSensor.convert_rh_cam_to_cuda_deg.
    f, r, u = -M[:3,2], M[:3,0], M[:3,1]
    deg = np.rad2deg([np.arcsin(np.clip(f[2],-1.,1.)),np.arctan2(-f[1],f[0]),np.arctan2(-r[2],u[2])])
    return np.r_[M[:3,3]*[100,-100,100],deg]


def remap(vertices, link, view, K, image, depth, plate, fallback):
    # Visible vertices in frame 0 get their measured (unlit) colour. For
    # occluded vertices borrow only from the same link, never a later image.
    H,W = depth.shape
    rel = np.linalg.inv(view) @ link
    v = vertices @ rel[:3,:3].T + rel[:3,3]
    z = -v[:,2]
    i = (W/2 + K*v[:,0]/np.maximum(z,.001)).astype(int)
    j = (H/2 - K*v[:,1]/np.maximum(z,.001)).astype(int)
    cand = np.where((z>.012)&(i>=0)&(i<W)&(j>=0)&(j<H))[0]
    y,x = j[cand],i[cand]
    valid = (abs(depth[y,x]-z[cand])<.004)&(np.max(abs(image[y,x].astype(float)-plate[y,x]),1)>8)
    cand = cand[valid]
    if len(cand)<4:
        return fallback,0
    nearest = cKDTree(vertices[cand]).query(vertices)[1]
    return image[j[cand],i[cand]][nearest].astype("f")/255,len(cand)


def metrics(x,y,mask):
    diff = np.abs(x[1:].astype("f")-y[1:].astype("f"))
    return dict(mae=float(diff.mean()), foreground_mae=float(diff[mask[1:]].mean()) if mask[1:].any() else None,
                p95=float(np.percentile(diff,95)), over_10=float((diff.max(axis=-1)>10).mean()),
                frame_mae=[float(v.mean()) for v in diff])


def benchmark(fn):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(9):
        t0 = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter()-t0)*200)
    return float(np.median(values))


def main(worker, budget=None, fixed_only=False, refine=False):
    root = worker/"usd"
    info = json.loads((root/"links.json").read_bytes())
    links = info["links"]
    assert links
    state = [dict(np.load(root/f"state{t}.npz")) for t in TIMES]
    geo = dict(np.load(root/"meshes.npz"))
    textured = "--texture" in sys.argv
    if textured:
        from sim_usdz import paint
        paint(geo,worker.parents[3]/"assets")
    plate = [dict(np.load(root/f"plate{t}.npz")) for t in TIMES]
    repeats = [dict(np.load(root/f"repeat{t}.npz")) for t in TIMES] if all(
        (root/f"repeat{t}.npz").exists() for t in TIMES) else []
    raw = np.load(worker/"observations.npz")
    mats = np.stack([row["transforms"] for row in state])
    print("links",len(links),"motion",np.max(abs(mats[:, :, :3,3]-mats[0,:,:3,3])),flush=True)
    if all("physics" in row for row in state):
        ph = np.stack([row["physics"] for row in state])
        ok = np.isfinite(ph).all(axis=(0,2)) & (np.linalg.norm(ph[:,:,3:],axis=2).min(0)>.8)
        if ok.any():
            print("physx",ok.sum(),"delta",np.max(abs(ph[:,ok,:3]-mats[...,:3,3][:,ok])),flush=True)
            mats[...,:3,3][:,ok] = ph[:,ok,:3]
            mats[:,ok,:3,:3] = Rotation.from_quat(ph[:,ok,3:].reshape(-1,4)).as_matrix().reshape(len(TIMES),-1,3,3)
    tf = np.stack([pose(row) for row in mats])
    poses = SplitSpaceSensor.convert_rh_links_to_cuda(torch.tensor(tf,dtype=torch.float32,device="cuda:0"))
    suffix = "" if budget is None else "-lod"
    if budget:
        from spatialrt.adapters.robolab import _decimate_single_group
        for j in range(len(links)):
            v, t, c = [geo[f"{key}{j}"] for key in "vfc"]
            limit = max(800,budget//len(links))
            if "--link-budgets" in sys.argv:
                path=links[j].lower()
                limit=6500 if "/rigid/" in path else (1600 if "finger" in path else (2000 if "base" in path else 2200))
            v, t, c, _, _ = _decimate_single_group(v, t, c, np.full(len(v),.4,dtype="f"),
                                                  None, limit)
            geo[f"v{j}"], geo[f"f{j}"], geo[f"c{j}"] = v,t,c
    reg = DynamicMeshRegistry()
    for j,name in enumerate(links):
        reg.add_link_mesh(geo[f"v{j}"],geo[f"f{j}"],name=name,vertex_colors_rgb=geo[f"c{j}"])
    print("camera names",state[0]["names"],"triangles",reg.build_dict()["num_tris"],flush=True)
    head_palette={}
    results = {}
    outputs = {}
    for idx,cname in enumerate(state[0]["names"]):
        if cname in ("cam_high","cam_head","head_camera","top_camera"):
            side = "head"
            truth = np.stack([raw[f"{t}_main_images"][0] for t in TIMES])
        else:
            side = "left" if "left" in cname else "right"
            truth = np.stack([raw[f"{t}_wrist_images"][0,int(side=="right")] for t in TIMES])
        if fixed_only and side != "head":
            continue
        bg = np.stack([row[f"im{idx}"] for row in plate])
        N,H,W,_ = truth.shape
        assert bg.shape == truth.shape
        view = np.stack([row[f"view{idx}"] for row in state])
        if all(f"pose{idx}" in row for row in state):
            ps = np.stack([row[f"pose{idx}"] for row in state])
            view[:,:3,3] = ps[:,:3]
            view[:,:3,:3] = Rotation.from_quat(ps[:,[4,5,6,3]]).as_matrix()
        delta = float(np.max(abs(view-view[0])))
        if side == "head":
            bg[:] = bg[:1].copy()
        real = (abs(truth.astype("f")-bg).max(-1)>20)
        K = state[0].get(f"lens{idx}",state[0][f"K{idx}"])
        f = float(K[0,0])
        print(cname,"fx",f,"delta",delta,"fg",float(real.mean()),flush=True)
        cams = torch.tensor(np.stack([camera(x) for x in view]),device="cuda",dtype=torch.float32)
        indices = torch.arange(N,device="cuda",dtype=torch.int32)
        depth = np.full((N,H,W),1.e4,dtype="f")
        sensor = GBufferSplitSpaceSensor(reg,bg,depth,N,fov_deg=np.degrees(2*np.arctan(W/(2*f))),exposure_scale=1.)
        def render():
            return sensor.render(poses,cams,indices,False)
        initial = render().cpu().numpy().copy()
        depth0 = sensor.render(poses[:1],cams[:1],indices[:1],True)[0,:,:,3].float().cpu().numpy()
        count = 0
        colors = []
        for j in range(len(links)):
            c, n = remap(geo[f"v{j}"],mats[0,j],view[0],f,truth[0],depth0,bg[0],geo[f"c{j}"])
            if refine and side=="head":
                head_palette[j]=(c,n)
            colors.append(c)
            count += n
        sensor.v_col[:,:3].copy_(torch.as_tensor(np.concatenate(colors)))
        sensor.v_col[:,3] = -1.
        corrected = render().cpu().numpy().copy()
        repeat = render().cpu().numpy().copy()
        fill = sensor.tile_counts.cpu().numpy()
        stats = dict(name=str(cname),triangles=sensor.T,vertices=sensor.V,calibrated_vertices=count,
            extrinsic_change=delta,mask_fraction=float(real[1:].mean()),overflow_tiles=int((fill>MAX_TILE_TRIS).sum()),
            original=metrics(initial,truth,real),calibrated=metrics(corrected,truth,real),
            repeat=metrics(repeat,corrected,real),plate_only=metrics(bg,truth,real),
            batch5_ms=benchmark(render),single_ms=benchmark(lambda:sensor.render(poses[:1],cams[:1],indices[:1],False)))
        if repeats:
            other = np.stack([row[f"im{idx}"] for row in repeats])
            stats["native_repeat"] = metrics(other,truth,real)
            stats["native_4x3_ms"] = float(np.median([r["batch_seconds"] for r in repeats]))*1000
            outputs[side+"_repeat"] = other
        if refine:
            import sim_surface
            sim_surface.test(reg,side,idx,bg,plate,repeats,view,mats,f,poses,cams,indices,sensor,truth,real,
                             outputs,stats,metrics,benchmark)
            # The moving left wrist sees bottles it could not see at t=0.
            # Share the head t=0 appearance for these objects, not a future frame.
            multi = [head_palette[j][0] if side=="left" and "/rigid/bottle/" in links[j]
                     and head_palette[j][1]>=4 else c for j,c in enumerate(colors)]
            if textured:
                multi = [geo[f"c{j}"] if "/rigid/bottle/" in path else multi[j] for j,path in enumerate(links)]
            sensor.v_col[:,:3].copy_(torch.as_tensor(np.concatenate(multi)))
            plus={}
            sim_surface.test(reg,side,idx,bg,plate,repeats,view,mats,f,poses,cams,indices,sensor,truth,real,
                             plus,stats,metrics,benchmark,only_warp=True)
            outputs[side+"_mixed"]=plus.pop(side+"_warp")
            outputs.update(plus)
        if side=="head" and delta<1e-6 and budget and not refine:
            # A second, unlit link-ID pass identifies unchanged visible surfaces.
            # Only t=0 frame and current poses are inputs to the correction.
            ids = GBufferSplitSpaceSensor(reg,np.zeros_like(bg[:1]),depth[:1],N,
                        fov_deg=np.degrees(2*np.arctan(W/(2*f))),exposure_scale=1.)
            assert len(links)<255
            ids.v_col[:,0] = (ids.v_link.float()+1)/255
            ids.v_col[:,3] = -1.
            first_label = ids.render(poses[:1],cams[:1],rgbd=False)[...,0].clone()
            fixed = torch.as_tensor(truth[:1],device="cuda:0")
            def synth(p,c):
                live = sensor.render(p,c,rgbd=False)
                lab = ids.render(p,c,rgbd=False)[...,0]
                # Per-link rotation and position are evaluated independently.
                same_p = ((p[:,:,:3]-poses[:1,:,:3]).abs().amax(2) < .01)
                same_q = (p[:,:,3:]*poses[:1,:,3:]).sum(2).abs() > .9999999
                same = torch.nn.functional.pad(same_p & same_q,(1,0))
                keep = (lab==first_label) & same.gather(1,lab.long().flatten(1)).view_as(lab)
                return torch.where(keep[...,None],fixed,live)
            cache = synth(poses,cams).cpu().numpy()
            mass = metrics(cache,truth,real)
            mass["batch5_ms"] = benchmark(lambda:synth(poses,cams))
            mass["single_ms"] = benchmark(lambda:synth(poses[1:2],cams[1:2]))
            mass["repeat_mae"] = metrics(synth(poses,cams).cpu().numpy(),cache,real)["mae"]
            print("reused",mass,flush=True)
            np.save(worker/"spatial-head.npy",cache)
            (worker/"spatial-head.json").write_text(json.dumps(mass))
            del ids
        if fixed_only:
            return
        print(side,json.dumps(stats),flush=True)
        results[side] = stats
        outputs.update({side+"_"+label:arr for label,arr in zip(("native","plate","raw","baked"),(truth,bg,initial,corrected))})
        del sensor
        (worker/f"spatial{suffix}.json").write_text(json.dumps(results,indent=2))
    np.savez(worker/f"spatial{suffix}.npz",**outputs)


if __name__ == "__main__":
    worker = Path(sys.argv[1])
    if "--refine" in sys.argv:
        main(worker,48000,refine=True)
        sys.exit(0)
    if "--fixed-only" in sys.argv:
        main(worker,48000,True)
        sys.exit(0)
    main(worker)
    if max(row["triangles"] for row in json.loads((worker/"spatial.json").read_bytes()).values()) > 48000:
        main(worker,48000)
