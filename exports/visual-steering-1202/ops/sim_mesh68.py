"""Read SAPIEN per-corner material inputs from the live mesh API before any decimation."""
import inspect, sys, os
from pathlib import Path
import sim_calibration67 as c
def main(out):
    out.mkdir()
    src=inspect.getsource(c.capture).split('    np.savez(out/"geo.npz"')[0]
    src=src.replace('len(getattr(face,"uvs",[]))','int(np.asarray(face.get_vertex_uv()).size//2)')
    src=src.replace('len(getattr(face,"normals",[]))','int(np.asarray(face.get_vertex_normal()).size//3)')
    src+="""
    (out/'stats.json').write_text(json.dumps(dict(names=names,parts=materials)))
    ep.env.offload(clear_cache=True)
"""
    ns=dict(vars(c))
    exec(compile(src,'<read-mesh>','exec'),ns)
    ns['capture'](out)
if __name__=='__main__':main(Path(sys.argv[1]))
