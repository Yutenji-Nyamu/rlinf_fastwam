"""Dump the visible USD rigid links for an off-policy renderer test on layout zero.

Runs only inside the disposable native Dojo replay. No middleware or teacher
is installed in the evaluated policy. Native backing plates use extra renders.
"""
import json
import numpy as np
import traceback


def array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def tris_for(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if len(counts) == 0 or counts.sum() != len(ids):
        return np.empty((0, 3), dtype=np.int32)
    if counts.min() == counts.max() == 3:
        return ids.reshape(-1, 3)
    start = counts.cumsum() - counts
    return np.concatenate([ids[start[counts>i+1, None]+np.array([0,i,i+1])] for i in range(1,int(counts.max())-1)])


def rigid(matrix):
    m = np.asarray(matrix).T.copy()
    u,_,v = np.linalg.svd(m[:3,:3])
    m[:3,:3] = u @ v
    if np.linalg.det(m[:3,:3]) < 0:
        m[:3,2] *= -1
    return m


def snapshot(loop, folder, i, with_depth=False):
    from pxr import Usd, UsdGeom, UsdPhysics
    import omni.usd
    import native_entry
    root = "/World/envs/env_0"
    stage = omni.usd.get_context().get_stage()
    base = stage.GetPrimAtPath(root)
    cache = UsdGeom.XformCache()
    folder.mkdir(exist_ok=True)
    if i == 0:
        groups, remove, payload = {}, set(), {}
        for p in Usd.PrimRange(base, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(p)
            if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() in ("proxy","guide"):
                continue
            link = p
            while link and link != base and not link.HasAPI(UsdPhysics.RigidBodyAPI):
                link = link.GetParent()
            if not link or link == base:
                continue
            label = str(link.GetPath())
            vs = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            tris = tris_for(mesh)
            if not len(tris) or vs.ndim != 2:
                continue
            rel = np.linalg.inv(rigid(cache.GetLocalToWorldTransform(link))) @ np.asarray(cache.GetLocalToWorldTransform(p)).T
            points = vs @ rel[:3,:3].T + rel[:3,3]
            attr = mesh.GetDisplayColorAttr().Get()
            color = np.asarray(attr[0] if attr else [0.46]*3)
            groups.setdefault(label,[]).append((points,tris,color))
            while p.IsInstanceProxy():
                p = p.GetParent()
            remove.add(str(p.GetPath()))
        links = sorted(groups)
        for j,key in enumerate(links):
            meshes = groups[key]
            starts = np.cumsum([0]+[len(v) for v,t,c in meshes])
            payload[f"v{j}"] = np.concatenate([x[0] for x in meshes]).astype("f")
            payload[f"f{j}"] = np.concatenate([x[1]+k for x,k in zip(meshes,starts)]).astype("i")
            payload[f"c{j}"] = np.concatenate([np.tile(x[2],(len(x[0]),1)) for x in meshes]).astype("f")
        meta = dict(links=links, remove=sorted(remove), sides=[str(v.GetPath()) for v in base.GetChildren()])
        (folder/"links.json").write_text(json.dumps(meta,indent=2))
        np.savez(folder/"meshes.npz",**payload)
        print("splitspace groups",len(links),len(remove),meta["sides"][:12],flush=True)
    meta = json.loads((folder/"links.json").read_bytes())
    names = meta["links"]
    cm = loop.env.obs_manager.camera_manager
    cams = cm.camera_names[0]
    log = dict(names=np.array(cams), transforms=np.array([
        rigid(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))) for path in names]))
    try:
        from omni.physx import get_physx_interface
        poses = []
        for name in names:
            pose = get_physx_interface().get_rigidbody_transformation(name)
            poses.append([*pose["position"],*pose["rotation"]] if pose["ret_val"] else [np.nan]*7)
        log["physics"] = np.asarray(poses)
    except Exception:
        traceback.print_exc()
    for j,(name,camera) in enumerate(zip(cams,cm.cameras[0])):
        log[f"K{j}"] = cm.get_camera_intrinsics(j,0)
        log[f"mount{j}"] = cm.get_camera_extrinsics(j,0)
        log[f"view{j}"] = rigid(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(camera.prim_path)))
        try:
            pos,quat = camera.get_world_pose(camera_axes="usd")
            log[f"pose{j}"] = np.r_[array(pos).reshape(3),array(quat).reshape(4)]
            log[f"lens{j}"] = array(camera.get_intrinsics_matrix())
        except Exception:
            traceback.print_exc()
    np.savez(folder/f"state{i}.npz",**log)
    # For a moving camera the matched plate still costs a native render. At
    # the fixed camera only the t=0 plate is used at inference in this test.
    changed = []
    # Same render products as the RGB cameras. Only the isolated diagnostic
    # records optical-axis Z. The native precision is metres.
    def depth_images():
        images = {}
        for j,cam in enumerate(cm.cameras[0]):
            try:
                z = array(cam.get_depth()).reshape(480,640).astype("f",copy=True)
                images[f"z{j}"] = z
                a=z[np.isfinite(z) & (z>0.)]
                print("cameraZ",i,j,len(a),np.percentile(a,[10,50,90]) if len(a) else "-",flush=True)
            except Exception:
                traceback.print_exc()
        return images
    if with_depth and i==0:
        for cam in cm.cameras[0]:
            try: cam.add_distance_to_image_plane_to_frame()
            except Exception: traceback.print_exc()
    try:
        for path in meta["remove"]:
            attr = UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr()
            if attr and attr.Get() != "invisible":
                changed.append((attr,attr.Get(),attr.HasAuthoredValueOpinion()))
                attr.Set("invisible")
        for _ in range(6):
            loop.env.render()
        loop.env.obs_manager.render_for_capture()
        clean = loop.env.obs_manager.get_obs()[0]
        np.savez(folder/f"plate{i}.npz",**(depth_images() if with_depth else {}),**{f"im{j}":native_entry.image_hwc(clean,[n]) for j,n in enumerate(cams)})
    finally:
        for attr,old,authored in changed:
            attr.Set(old) if authored else attr.Clear()
        for _ in range(4):
            loop.env.render()
    import time
    start = time.perf_counter()
    loop.env.obs_manager.render_for_capture()
    repeated = loop.env.obs_manager.get_obs()
    rows = {f"im{j}":native_entry.image_hwc(repeated[0],[n]) for j,n in enumerate(cams)}
    rows["batch_seconds"] = time.perf_counter()-start
    np.savez(folder/f"repeat{i}.npz",**rows,**(depth_images() if with_depth else {}))
    print("splitspace captured",i,cams,flush=True)
