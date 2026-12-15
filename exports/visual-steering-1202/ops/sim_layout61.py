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


def layout(folder, idx):
    i=0
    from pxr import Usd, UsdGeom, UsdPhysics
    import omni.usd
    import native_entry
    root = f"/World/envs/env_{idx}"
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

    return links
