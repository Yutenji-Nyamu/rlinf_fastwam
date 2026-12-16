"""Inspect Dojo material coordinates under pxr only. No Kit, renderer or policy invocation."""
from pathlib import Path
import json,os,sys
import numpy as np
from pxr import Usd,UsdGeom,UsdShade


def inspect(repo,key):
    source=repo/f'Assets/Object/RoboDojo/Rigid/bottle/{key:05d}/object.usdz'
    stage=Usd.Stage.Open(str(source))
    paths=[]
    for prim in stage.Traverse():
        if not (prim.IsA(UsdShade.Shader)or prim.IsA(UsdShade.Material)):continue
        values={}
        for a in prim.GetAttributes():
            if a.GetName().startswith('inputs:')and a.HasValue():
                value=a.Get()
                if hasattr(value,'path'):value=Path(value.path).name
                values[a.GetName()]=str(value)[:90]
        if values:
            paths.append(dict(name=str(prim.GetPath()),inputs=values))
    return paths


def main(repo,d):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    d.mkdir()
    s=d.parents[1]
    from sim_usdz import export
    audit={}
    for j in range(8):
        current=s/'accel65'/f'recheck65/{1+j//4}/case/worker/layout{4+j%4}'
        links=json.loads((current/'links.json').read_bytes())['links']
        keys=[int(v.split('/')[-1].split('_')[1])for v in links if '/rigid/bottle/'in v]
        if all(str(k)in audit for k in keys):continue
        asset=d/f'layout{j}'
        export(repo,asset,current)
        for part in json.loads((asset/'textures.json').read_bytes()):
            k=part['asset']
            if str(k)in audit:continue
            part['prims']=inspect(repo,k)
            part['folder']=asset.name
            audit[str(k)]=part
        (d/'materials.json').write_text(json.dumps(audit,indent=2))
    print('unique assets',len(audit))


if __name__=='__main__':
    main(Path(sys.argv[2]),Path(sys.argv[1]))
