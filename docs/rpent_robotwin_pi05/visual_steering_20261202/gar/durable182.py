"""Keep the 500-update GAR resume point valid across an interrupted save or rotation."""
import importlib.util,json,math,sys
from budget182 import length,saved

def stage_worker(source):
    old='        ckpt.save(self,save_path,step)'
    assert source.count(old)==1
    # Per-rank summaries precede the save barrier. No extra collective, no copies of weights.
    return source.replace(old,'''        import math
        storage.write_json(self.job117/f'pending182-{self._rank}.json',
                           dict(rank=self._rank,stage=self.job117.name,step=int(step),
                                n=len(self.loss118),total=math.fsum(self.loss118)))
'''+old)

def stage_rotation(source):
    # Commit the new pointer while the preceding checkpoint is still resumable.
    begin=source.index('    for s in present:\n        if s in rolling:')
    end=source.index('    record = dict(latest=step,',begin)
    ret=source.index('    return record',end)
    assert 'write_json(job / "retention118.json", record)' in source[end:ret]
    fixed=source[:begin]+source[end:ret]+source[begin:end]+source[ret:]
    # Unpublish old inference-only markers before removing their payload.
    return fixed.replace('for rel in (WEIGHTS, POLICY, INFER):','for rel in (INFER, WEIGHTS, POLICY):')

def recover(job,mode,h):
    """Owner only, no live writer. Finish a verified save not yet indexed by rotate()."""
    k=saved(job,mode)
    step=k+500
    path=job/'checkpoints'/f'global_step_{step}'
    marker=path/'size_complete.json'
    if not marker.is_file():return k
    def read(p):return json.loads(p.read_bytes())
    recipe=read(job/'recipe.json')
    info=read(marker);policy=read(path/'size_policy.json')
    n=length(mode)
    if (job.name!=dict(joint='gar182-five',single='gar182-drawer')[mode]
        or path.resolve()!=path or step>n or recipe['name']!=job.name or recipe['steps']!=n
        or recipe['retained']!=[n,n*9//10] or policy['gar_parent']!=recipe['parent']
        or info['stage']!=job.name or info['step']!=step or policy['step']!=step
        or info['storage']!=policy['gar_format'] or not policy['gar_guided']):
        raise ValueError('mismatched pending save')
    rows=[read(job/f'pending182-{i}.json') for i in range(2)]
    for i,v in enumerate(rows):
        if (v['rank'],v['stage'],v['step'],v['n'])!=(i,job.name,step,500) or not math.isfinite(v['total']):
            raise ValueError('mismatched pending loss')
    loss=math.fsum(v['total'] for v in rows)/1000
    spec=importlib.util.spec_from_file_location('recover_storage182',h/'storage159.py')
    st=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(h.parents[3]/'training'))
    try:spec.loader.exec_module(st)
    finally:sys.path.pop(0)
    files=st.inventory(path)
    if (set(files)!={st.POLICY,st.WEIGHTS,*st.SHARDS} or sum(files.values())!=info['bytes']
        or any(files[f]<1_000_000 for f in (st.WEIGHTS,*st.SHARDS))):
        raise ValueError('incomplete pending payload')
    st.GUIDED=job.name;st.EVERY=10**6
    st.commit(job,step,loss,recipe['retained'],recipe['parent'])
    print('Indexed interrupted full save',job.name,step,loss,flush=True)
    return saved(job,mode)
