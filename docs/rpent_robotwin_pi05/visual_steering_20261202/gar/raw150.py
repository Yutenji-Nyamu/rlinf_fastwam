"""Load just gar117-raw 50k through the original strict loader, then attach an inert marker.
No trained GAR tensor, slot or post-generation target replacement is used."""
from pathlib import Path
import inspect,json

def check(cp):
    cp=Path(cp)
    meta=json.loads((cp/'size_policy.json').read_bytes())
    assert cp.resolve()==cp and cp.parts[-3:]==('gar117-raw','checkpoints','global_step_50000')
    assert meta['step']==50000 and meta['gar_guided'] is False and meta['gar_format']=='gar-ae-125'

def adapt_raw(policy):
    def transform(fn,before,after):
        code=inspect.getsource(fn)
        if code.count(before)!=1:raise RuntimeError('Incompatible '+fn.__name__)
        exec(compile(code.replace(before,after),'raw150-'+fn.__name__,'exec'),vars(policy))
    policy.check_raw150=check
    transform(policy.configure, '    if (not meta.get("gar_guided") or',
              '    check_raw150(checkpoint)\n    if (meta["gar_guided"] is not False or')
    transform(policy.serve,'''        install(model)
        return original(model, path).requires_grad_(False).eval()''',
              '''        model=original(model, path)
        install(model)
        assert not model.gar_mask_proj.weight.count_nonzero().item()
        print('RAW150 strict 50k, marker=0',flush=True)
        return model.requires_grad_(False).eval()''')
