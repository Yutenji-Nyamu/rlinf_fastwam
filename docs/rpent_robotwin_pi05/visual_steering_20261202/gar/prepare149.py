"""Build isolated, paired GAR recipes. Both use retry_data148, existing mixed cache and fresh optimizer."""
from pathlib import Path
import json,os,sys,subprocess,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
raw=Path(json.loads((G/'finished.json').read_bytes())['raw'])
jobs=raw.parents[2]
W='actor/model_state_dict/full_weights.pt'
old=jobs/'gar143-one/checkpoints/global_step_48000'

# The raw parent has no marker. A guided parent has one more tensor.
# Load all shared parameters strictly through the verified raw loader, then put its own marker back.
warm="""        original=ckpt.load_weights
        marker=[]
        def load(path):
            assert Path(path).parents[2].name=='global_step_48000'
            state=original(path)
            marker.append(state.pop('gar_mask_proj.weight'))
            return state
        with patch.object(ckpt,'load_weights',load):
            model=super().model_provider_func()
        w=model.gar_mask_proj.weight
        assert len(marker)==1 and marker[0].shape==w.shape and w.numel()==14336
        with torch.no_grad():
            w.copy_(marker[0])
        assert torch.equal(w.detach().cpu(),marker[0].to(w.dtype)) and torch.count_nonzero(w)>0
        print('WARM149 restored 48k expert and marker',flush=True)"""

def build(arm):
    assert arm in 'ab'
    dst=G/f'train149{arm}'
    job=f'gar149{arm}-one'
    assert not (jobs/job).exists()
    dst.mkdir(exist_ok=True)
    checks={}
    for f in sorted((G/'train148').iterdir()):
        if f.suffix not in ['.json','.py'] or f.name=='passed143.json':continue
        c=f.read_text()
        if f.suffix=='.py':
            c=c.replace('gar148-one',job).replace('probe148','probe149'+arm).replace('One148','One149'+arm)
            if f.name=='train142.py':
                c=c.replace("    cfg.runner.resume_dir=None","    cfg.runner.resume_dir=None"+("\n    a.gar_parent=str(jobs/'gar143-one/checkpoints/global_step_48000')" if arm=='b' else ''))
                c=c.replace("data=cfg.actor.recovery_key142,","retry=cfg.actor.addition143.split('-retry-')[-1],starts=20080,data=cfg.actor.recovery_key142,")
            if f.name=='train142_worker.py' and arm=='b':
                assert c.count('        model=super().model_provider_func()')==1
                c=c.replace('        model=super().model_provider_func()',warm)
            compile(c,f.name,'exec')
        out=dst/f.name
        if not out.exists():out.write_text(c)
        assert out.read_text()==c
        checks[f.name]=hashlib.sha256(out.read_bytes()).hexdigest()
    return dict(parent=str(raw if arm=='a' else old),job=job,files=checks)

if __name__=='__main__':
    from gar_priority117 import PY
    assert raw.name=='global_step_50000' and all((p/W).is_file() for p in (old,raw))
    assert json.loads((old/'size_policy.json').read_bytes())['gar_guided']
    bank=json.loads((H/'bank148.json').read_bytes())
    assert len(bank['rows'])==12
    spec={a:build(a) for a in 'ab'}
    for a in 'ab':
        here=G/f'train149{a}'
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[here,B/'training',B/'rlinf',B/'ops'])),
                 CUDA_VISIBLE_DEVICES='',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
        subprocess.run([PY,'-Bu',here/'train142.py','check'],env=env,cwd=B,check=True)
        print('CPU149',a,spec[a]['job'],spec[a]['parent'],flush=True)
    (H/'ready149.json').write_text(json.dumps(spec))
