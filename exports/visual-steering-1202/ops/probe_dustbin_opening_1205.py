"""CPU-only asset inspection; does not select or apply annotation targets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(args.mesh, force='scene')
    mesh = loaded.to_geometry() if hasattr(loaded, 'to_geometry') else loaded.dump(concatenate=True)
    v = np.asarray(mesh.vertices)
    # RoboTwin q=[.5,.5,.5,.5] maps local (x,y,z) to world (z,x,y).
    xyz = v[:, [2, 0, 1]]
    triangles = xyz[np.asarray(mesh.faces)]
    heights = triangles[:, :, 2].mean(axis=1)
    colors = plt.colormaps['viridis']((heights-v[:, 1].min())/np.ptp(v[:, 1]))
    fig = plt.figure(figsize=(15, 5), constrained_layout=True)
    for i, (title, elev, azim) in enumerate([('Top; color = height', 90, -90), ('Oblique', 30, -60), ('Front', 5, -90)]):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors='none'))
        ax.set(xlim=(xyz[:,0].min(),xyz[:,0].max()), ylim=(xyz[:,1].min(),xyz[:,1].max()), zlim=(xyz[:,2].min(),xyz[:,2].max()), title=title)
        ax.set_box_aspect(np.ptp(xyz,axis=0))
        ax.view_init(elev=elev, azim=azim)
    fig.savefig(args.output/'mesh-views.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    rows=[]
    for ax, fraction in zip(axes.flat, [.7,.8,.9,.94,.95,.96,.97,.98]):
        y=float(v[:,1].min()+fraction*np.ptp(v[:,1]))
        section=mesh.section(plane_origin=[0,y,0],plane_normal=[0,1,0])
        row=dict(fraction=fraction, local_y=y, loops=[])
        if section is not None:
            for j,curve in enumerate(section.discrete):
                p=np.asarray(curve)[:,[0,2]]
                ax.plot(p[:,0],p[:,1],label=str(j),linewidth=1)
                row['loops'].append(dict(index=j,points=len(p),bounds=[p.min(axis=0).tolist(),p.max(axis=0).tolist()],center=((p.min(axis=0)+p.max(axis=0))/2).tolist()))
        ax.set(title=f'{fraction:.2f} height, y={y:.4f}',aspect='equal',xlim=(-1.7,1.7),ylim=(-1.15,1.15))
        ax.legend(fontsize=7)
        rows.append(row)
    fig.savefig(args.output/'horizontal-sections.png',dpi=160)
    plt.close(fig)
    result=dict(mesh=str(args.mesh),vertices=len(v),faces=len(mesh.faces),bounds=mesh.bounds.tolist(),sections=rows)
    (args.output/'mesh-evidence.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(output=str(args.output),vertices=len(v),faces=len(mesh.faces))))


if __name__=='__main__':
    main()
