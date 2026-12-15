"""Head view only. Separate background left behind from a moving robot and remove its shadow."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter

def main(root):
    dst=root/'shadow/DE/spatial/worker'
    frames=dict(np.load(dst/'spatial-lod.npz'))
    truth=frames['head_native']
    first=truth[0]
    base=frames['head_fixed']
    empty=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    tags={'uv':[],'tint':[],'detail':[],'nohistory':[],'gpu':[],'leftuv':[],'lefttint':[]}
    logs=[]
    ids=[np.load(dst/f"id-{t}.npz")['ids'] for t in range(0,201,50)]
    v0=ids[0]
    def lerp(img,col,a):
        return (img+(col.astype(float)-img)*a[...,None]).clip(0,255).round().astype("uint8")
    def fuzzy(mask,r,s):
        return gaussian_filter(maximum_filter(mask.astype('f'),size=2*r+1),s)
    region0=((v0>=1)&(v0<=15))
    delta=np.abs(first.astype('f')-empty)
    # Changed size of the arm's shadow beyond the rasterized silhouettes.
    for i,v in enumerate(ids):
        now=(v>=1)&(v<=15)
        uncovered=(v<0)&region0
        static=(v==v0)&((v==0)|(v>15))
        staticbg=(v<0)&(v0<0)
        moved=(v!=v0)&(region0|now)
        active=fuzzy(moved,4,1.5)
        surface=fuzzy(region0|now,16,5)
        w=(v<0).astype('f')
        active_desk=fuzzy(moved,34,9)*w
        # Existing dark-arm correction as baseline. Keep objects that did not move.
        still=lerp(base[i],first,fuzzy(static,0,1)*(1-active))
        tags['uv'].append(still)
        blank=lerp(still,empty,active_desk)
        tags['tint'].append(blank)
        # Estimate brightness on the fixed table from corresponding visible pixels only.
        stable=(v0<0)&(v<0)&(delta.max(-1)<36)&(empty.mean(-1)>30)
        gain=(first[stable].mean(0)/empty[stable].mean(0)).clip(.8,1.2)
        corrected=lerp(still,empty*gain,active_desk)
        tags['detail'].append(corrected)
        # Chromatic soft edges outside projected foreground.
        blurred=gaussian_filter(blank.astype('f'),(.78,.78,0))
        tags['nohistory'].append(lerp(blank,blurred,surface))
        # Arm and footprint are mobile. Re-use fixed background outside their union.
        tags['gpu'].append(lerp(first,blank,surface))

        # Compare temporal stabilization using only the second exposure at t=0.
        r0=frames['head_repeat'][0]
        quiet=(v==v0)&((v==0)|(v>15)|(v<0))
        keep=gaussian_filter(quiet.astype('f'),1.1)*(1-active)
        tags['leftuv'].append(lerp(still,r0,.5*keep))
        tags['lefttint'].append(lerp(still,r0,keep))
        log={}
        for label,mask in [('left_arm',(v>=5)&(v<=15)),('bottle',(v>0)&(v<5)),('right_or_bin',(v==0)|(v>15)),('revealed',uncovered),('near_bg',staticbg&(active_desk>.1)),('far_bg',staticbg&(active_desk<=.1))]:
            def err(img):
                return round(float((abs(img.astype("f")-truth[i])*mask[...,None]).mean()),4)
            log[label]=[round(float(mask.mean()),4),err(base[i]),err(blank),err(frames["head_repeat"][i])]
        logs.append(log)
    scores={}
    for key,arr in tags.items():
        frames['head_'+key]=np.stack(arr)
        for side in ('left','right'):frames[side+'_'+key]=frames[side+'_leftdetail']
        scores[key]=round(float(abs(frames['head_'+key][1:].astype("f")-truth[1:]).mean()),4)
    print(scores,logs[3])
    (dst/'halo.json').write_text(json.dumps(dict(errors=logs,mae=scores)))
    np.savez(dst/'revised.npz',**frames)
    (dst/'revised.npz').replace(dst/'spatial-lod.npz')
if __name__=='__main__':main(Path(sys.argv[1]))
