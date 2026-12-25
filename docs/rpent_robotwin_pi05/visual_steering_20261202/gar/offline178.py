"""Saved proposals -> decision table. Truth and controller labels are scoring data only."""
from observations177 import M,O,np,json
from collect178 import V,SOURCES,calibrate,episodes
from holdout178 import EXTRA,files
from geometry177 import choose
from scene178 import check,route
import collections,time,os
def read_batch(tag):
    if tag in dict(EXTRA):
        with np.load(V/f'{tag}.npz')as a:
            return [a[k] for k in ['q','left','xy','obs','wrist','mass','z']]
    with np.load(O/f'{tag}.npz')as a:q,l,o,z=[a[k]for k in ['q','left','obs','z']]
    with np.load(V/f'{tag}_scene.npz')as a:xy=a['xy']
    w=np.load(O/f'{tag}_patch.npy')
    mass=np.load(V/f'{tag}_area.npy')
    return q,l,xy,o,w,mass,z
def series(tag,h):
    if tag in dict(EXTRA):
        for f in files(h):yield f.parents[3].name,'-',f
    else:
        for step,ch,root in episodes(h):yield step,ch,root/'reaction.jsonl'
def norms(a):return np.linalg.norm(a,axis=-1)
def pcts(x):return np.nanpercentile(x,[50,90,99,100]).round(3).tolist()
