"""Separate the desk, static geometry and the old gripper footprint; exclude current RGB in candidate construction."""
import cv2,numpy as np
from pathlib import Path
from sim_ground64 import Table, grow

def prepare(root):
    folder=root.parent/'accel61/policy3/0/case/worker'
    orig=np.load(folder/'input0.npz')
    first=orig['main'][7]
    pose0=orig['physics7']
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    surface=Table(folder,7,first,orig['view'][3],pose0,plate)
    previous=np.maximum.reduce([m for m,link in zip(surface.start,surface.prim) if '/dustbin' not in link])
    for t in (550,600):
        pose=np.load(folder/f'input{t}.npz')['physics7']
        src=np.load(root.parent/f'accel65/filtered-uv-{t}.npy')
        tags=dict(np.load(root/f'zone{t}.npz'))
        dyn=tags['robot0']|tags['robot1']
        prevbot=np.zeros_like(dyn)
        for i in range(1,5):
            if pose[i,2]>=pose0[1:5,2].min()-.12:dyn|=tags[f'bottle{i}']
            prevbot|=surface.start[i]>0
        board=(surface.board>0)
        # Preserve all projected, currently visible arms and above-table objects.
        free=grow(dyn.astype('uint8'),5)==0
        old=grow(previous,9)>0
        static=free&~old
        def patch(mask,origin,ref):
            return np.where(mask[:,:,None],ref,origin)
        desk=patch(board&free,src,surface.clear)
        still=patch(static,src,first)
        bg=patch(static,desk,first)
        # In the original fixed view the bin remains behind the desk.
        left=tags['dustbin']&(np.arange(board.shape[1])<200)
        nb=patch(left&free&~board,desk,first)
        variants=dict(plate=desk,static=still,both=bg,binedge=nb)
        masks=dict(still=static,cleared=board&old&free,desk=board&free,
                   binvisible=left&~board,binhidden=left&board,oldarm=old&~prevbot&free,
                   oldbottle=prevbot&free,arm=tags['robot0'],remaining=~(board&free)&~left)
        # Reference an actually visible dark part of the interior instead of copying
        # the reset gripper into the hole left by an object below the rim.
        inside=left&~board&free
        samples=inside&~old&(first.max(axis=2)<48)
        if int(samples.sum())>100:
            base_color=np.median(first[samples],axis=0).astype('uint8')
            core=cv2.erode(inside.astype('uint8'),np.ones((5,5),'uint8'))>0
            restore=core&(old|(src.max(axis=2)>64))
            safe=patch(restore,src,base_color)
            combo=patch(restore,desk,base_color)
            variants.update(interior=safe,combined=combo)
            masks.update(interiorOnly=restore)
        np.savez_compressed(root/f'parts{t}.npz',**masks)
        np.savez_compressed(root/f'alts{t}.npz',**variants)
        for key,image in variants.items():
            cv2.imwrite(str(root/f'{key}{t}.png'),image[:,:,::-1])
if __name__=='__main__':
    import sys
    prepare(Path(sys.argv[1]))
