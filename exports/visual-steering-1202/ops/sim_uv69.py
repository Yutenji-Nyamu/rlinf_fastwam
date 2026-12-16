"""Read SAPIEN per-corner material inputs from the live mesh API before any decimation."""
import inspect, sys, os
from pathlib import Path
import sim_calibration67 as c
def main(out):
    out.mkdir()
    src=inspect.getsource(c.capture).split('    np.savez(out/"geo.npz"')[0]
    src=src.replace('len(getattr(face,"uvs",[]))','int(np.asarray(face.get_vertex_uv()).size//2)')
    src=src.replace('len(getattr(face,"normals",[]))','int(np.asarray(face.get_vertex_normal()).size//3)')
    src=src.replace('materials.append(dict(link=',"""uv=np.asarray(face.get_vertex_uv()).reshape(-1,2)
                        norm=np.asarray(face.get_vertex_normal()).reshape(-1,3)
                        texture=getattr(face.material,'base_color_texture',None)
                        texinfo={}
                        if texture is not None:
                            texinfo={k:str(getattr(texture,k,None))[:65] for k in ('width','height','format','srgb')}
                        materials.append(dict(base=col.tolist(),range_uv=np.ptp(uv,axis=0).tolist(),bounds=[uv.min(axis=0).tolist(),uv.max(axis=0).tolist()],
                            unit=float((abs(np.linalg.norm(norm,axis=1)-1)<.01).mean()),texture=texinfo,
                            rough=float(face.material.roughness),metal=float(face.material.metallic),area=float(np.linalg.norm(np.cross(arr[tri[:,1]]-arr[tri[:,0]],arr[tri[:,2]]-arr[tri[:,0]]),axis=1).sum()/2),link=""")
    src+="""
    (out/'stats.json').write_text(json.dumps(dict(names=names,parts=materials)))
    ep.env.offload(clear_cache=True)
"""
    ns=dict(vars(c))
    exec(compile(src,'<read-mesh>','exec'),ns)
    ns['capture'](out)
if __name__=='__main__':main(Path(sys.argv[1]))
