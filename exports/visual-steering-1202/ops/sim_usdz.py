"""Read the *visual* mesh's USDZ texture coordinates for the archived Dojo layout.
No simulator is launched. Assets stay in the user's experiment directory.
"""
import json, os, sys, subprocess, zipfile
from pathlib import Path

def export(repo, workspace, capture):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdShade
    names=json.loads((capture/"links.json").read_bytes())["links"]
    original=np.load(capture/"meshes.npz")
    workspace.mkdir(exist_ok=True)
    specs=[]
    for j,name in enumerate(names):
        if "/rigid/bottle/" not in name: continue
        idx=int(name.split("/")[-1].split("_")[1])
        source=repo/f"Assets/Object/RoboDojo/Rigid/bottle/{idx:05d}/object.usdz"
        stage=Usd.Stage.Open(str(source))
        mesh,=[UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "/visual" in str(p.GetPath())]
        prim=mesh.GetPrim()
        attrib,=[v for v in UsdGeom.PrimvarsAPI(prim).GetPrimvars() if v.GetPrimvarName() in ("st","uv")]
        uv=np.asarray(attrib.ComputeFlattened(),np.float32)
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=int)
        index=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
        if str(attrib.GetInterpolation())=='vertex':uv=uv[index]
        else:assert str(attrib.GetInterpolation())=="faceVarying"
        assert len(uv)==len(index)
        start=counts.cumsum()-counts
        triangles=np.concatenate([index[start[counts>i+1,None]+np.array([0,i,i+1])] for i in range(1,int(counts.max())-1)])
        assert np.array_equal(triangles,original[f"f{j}"])
        assert len(mesh.GetPointsAttr().Get())==len(original[f"v{j}"])
        parts={str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath()):
               np.asarray(UsdGeom.Subset(p).GetIndicesAttr().Get(),int) for p in prim.GetChildren() if p.IsA(UsdGeom.Subset)}
        layers=np.full(len(counts),-1,dtype='i')
        files=[]
        with zipfile.ZipFile(source) as z:
            for p in stage.Traverse():
                if p.GetName() not in ("tex_base_color","baseColorTex","Image_Texture"):continue
                a=p.GetAttribute("inputs:texture") or p.GetAttribute("inputs:file")
                key=a.Get().path.removeprefix("./")
                slot=len(files)
                filename=f"tex_{j}_{slot}"+Path(key).suffix
                (workspace/filename).write_bytes(z.read(key))
                files.append(filename)
                if parts: layers[parts[str(p.GetParent().GetPath())]]=slot
                else: layers[:]=slot
        assert files and (layers>=0).any()
        np.savez(workspace/f"uv{j}.npz",index=index,uv=uv,layer=np.repeat(layers,counts))
        specs.append(dict(index=j,asset=idx,files=files,triangles=len(triangles),material_faces=[int((layers==t).sum())for t in range(-1,len(files))]))
    assert len(specs)==4
    (workspace/"textures.json").write_text(json.dumps(specs,indent=2))
    print(specs)

def prepare(home):
    import sim_trial_queue as s
    plan=s.read(s.FORMAL/"plan.json")
    exe=Path(plan["native_python"])
    pp=exe.parents[1]
    kit=pp/"lib/python3.11/site-packages/isaacsim"
    lib=next((kit/"extscache").glob("omni.usd.libs-*"))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(lib),PXR_WORK_THREAD_LIMIT="2",OPENBLAS_NUM_THREADS="1",
             LD_LIBRARY_PATH=f"{lib}/bin:{lib}/lib:{kit}/kit:{kit}/kit/kernel/plugins:{pp}/lib")
    subprocess.run([exe,"-B",Path(__file__),"usd",plan["native_repo"],home/"assets",
                    home.parent/"profile58/DE/spatial/worker/usd"],env=env,check=True,timeout=90)

def paint(geo,workspace):
    import numpy as np
    from spatialrt.adapters.robolab import _load_texture_rgb_srgb, _sample_uv_bilinear_srgb
    from PIL import Image
    for r in json.loads((workspace/"textures.json").read_bytes()):
        j=r["index"]
        x=np.load(workspace/f"uv{j}.npz")
        index,layer,uv=x["index"],x["layer"],x["uv"]
        cols=np.zeros((len(index),3),np.float32)
        valid=layer>=0
        for i,file in enumerate(r["files"]):
            path=workspace/file
            tex=_load_texture_rgb_srgb(str(path))
            if tex is None:
                rgb=np.asarray(Image.open(path).convert("RGB"),dtype=np.float32)/255
                tex=rgb,rgb
            cols[layer==i]=_sample_uv_bilinear_srgb(tex,uv[layer==i])
        dst=geo[f"c{j}"]
        count=np.bincount(index[valid],minlength=len(dst))
        for k in range(3):
            value=np.bincount(index[valid],weights=cols[valid,k],minlength=len(dst))
            dst[count>0,k]=value[count>0]/count[count>0]
        print("texture",j,len(dst),int((count>0).sum()),dst.mean(0),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="usd": export(*map(Path,sys.argv[2:]))
    else:prepare(Path(sys.argv[1]))
