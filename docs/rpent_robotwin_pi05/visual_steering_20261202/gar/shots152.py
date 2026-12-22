"""Read the original head cameras and measured object motion for the paired-trace viewer."""
from pathlib import Path
import sys,os,subprocess,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
D=G/'train152'
sys.path[:0]=[str(D),str(B/'training'),str(B/'rlinf'),str(B/'ops')]
if __name__=='__main__' and sys.argv[1]=='check':
    from gar_priority117 import PY
    os.execve(PY,[str(PY),'-Bu',__file__,'test'],dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=':'.join(sys.path[:4])))
import train142
import style_data152 as ds
import numpy as np,torch,json
from omegaconf import OmegaConf,open_dict
cfg=OmegaConf.load(max((Path(json.loads((G/'finished.json').read_bytes())['raw']).parents[2]/'gar149a-one/launches').glob('*/size_ranking.yaml')))
cfg.data.num_workers=0
import capture152 as cap
from unittest.mock import patch
import tempfile
with tempfile.TemporaryDirectory(dir=H) as t:
    tmp=Path(t);bank=tmp/'frames152';bank.mkdir()
    for name in ['bank148','bank148.json']:(tmp/name).symlink_to(H/name)
    info=[]
    rows=json.loads(Path(cfg.actor.mix142).read_bytes())['all'][:50]

    info=[]
    from openpi.training import data_loader as dl
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    ref=rows[0]['root'];model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    raw=dl.create_torch_dataset(dc,c.model.action_horizon,c.model)

    import io,base64
    from PIL import Image
    shapes=set()
    def view(a):
        f=io.BytesIO()
        img=Image.fromarray(a)
        assert a.ndim==3 and a.shape[-1]==3 and a.dtype==np.uint8
        if a.shape not in shapes:print('native shape',a.shape,flush=True);shapes.add(a.shape)
        img.save(f,format='JPEG',quality=85)
        return base64.b64encode(f.getvalue()).decode()
    sets={}
    sources=json.loads((H/'frames152/manifest.json').read_bytes())
    for r in sources:
        if r['style']=='recovery':continue
        k=r['seed'];ep=r['episode'];case=sets.setdefault(k,{'text':r['text']})
        for tag in [r['style']]+(['normal']if not 'normal'in case else []):
            if tag=='normal':
                path=H/f'variants152/{k}-normal.npz'
                with np.load(path)as z:
                    xyz=z['xyz'];events=json.loads(str(z['events']))
                n=json.loads((H/f'variants152/{k}.json').read_bytes())['normal']['n']
                start=json.loads((H/'match152.json').read_bytes())[str(ep)]['index']
            else:
                with np.load(H/'frames152'/(r['key']+'.npz'))as z:
                    xyz=z['physical'];rgb=z['rgb']
                events=r['events'];n=r['n']
            assert len(xyz)>=n
            height=np.round((xyz[:n,2]-xyz[0,2])*1000,1).tolist()
            marks={}
            for event in ['pick','align','across','place']:
                a,b=events[event];t=int(round((a+b)/2))
                if tag=='normal':
                    v=raw[start+t]
                    assert int(v['episode_index'])==ep
                    img=np.asarray(v['observation.images.cam_high'])
                    if img.shape[0]==3:img=img.transpose(1,2,0)
                    if img.dtype!=np.uint8:img=np.rint(255*img).astype('uint8')
                else:
                    pos=int(np.argmin(np.abs(np.array(r['starts'])-t)))
                    t=r['starts'][pos]
                    img=rgb[pos,0]
                marks[event]=dict(t=t,pic=view(img))
            case[tag]=dict(n=n,z=height,marks=marks,events=events)
        if len(case)==5:print(k,len(sets),flush=True)
    assert len(sets)==34 and all(len(s)==5 for s in sets.values())
    (H/'shots152.json').write_text(json.dumps(sets,separators=(',',':')))
    print('views',len(sets)*16,flush=True)
