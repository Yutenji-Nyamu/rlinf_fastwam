"""Adapt the frozen 182 deck copy for GAR 185. RLinf performs both backwards.

Call patch(folder) once on a new copy of the 182 joint B32 deck. The owner
provides active159.json and an independent 64-wide draw schedule, starts the
shared-memory lease and controls checkpoint rotation. The base stays unchanged.
"""
from pathlib import Path


def once(s, before, after):
    if s.count(before)!=1:
        raise ValueError('185 expected once in copied 182 source: '+repr(before))
    return s.replace(before,after)


def patch(folder):
    folder=Path(folder)
    if folder.name.startswith('train182-') or (folder/'passed143.json').exists():
        raise ValueError('stage a fresh 185 deck')
    edits={}
    def put(name, text):
        compile(text, name, 'exec')
        edits[folder/name]=text

    # Scope the admission rule to our launch copy. Keep the previous template.
    s=(folder/'train142.py').read_text()
    s=once(s,'B32 probe, or resume the isolated 50k','B64 probe, or resume the isolated 125k')
    s=once(s,"JOB='gar182-five'","JOB='gar185-five'")
    s=once(s,'    a.global_batch_size=32','    a.global_batch_size=64')
    s=once(s,'    a.gar_keep=[200000,180000]','    a.gar_keep=[125000,112500,100000]')
    s=once(s,'        a.recovery_key142=key','''        # Fixed t=1 skips sample_time; the paired stochastic-time hook does not apply.
        a.size_paired_flow_draws=False
        a.recovery_key142=key''')
    s=once(s,"    loc=HERE.parent/'handoff182'",'''    assert a.optim.total_training_steps==125000 and a.optim.lr_warmup_steps==1000''')
    s=once(s,'if recipe_file.is_file() else 200000)','if recipe_file.is_file() else 125000)')
    s=once(s,"        cfg.runner.max_steps=math.ceil(len(np.load(Path(active['map']).parent/'order.npy'))/a.global_batch_size)",
           """        # Prefill runs one microbatch per rank, no backward or optimizer.
        cfg.runner.max_steps=math.ceil(len(np.load(Path(active['map']).parent/'order.npy'))/(2*a.micro_batch_size))""")
    s=once(s,"sum(r['hist'])==192","sum(r['hist'])==384 and r['cache']['batches']==24")
    s=once(s,'mode!="run" else 200000','mode!="run" else 125000')
    s=once(s,'batch=32,micro=16,layers=12','batch=64,micro=16,accumulation=2,layers=12')
    s=once(s,"[200000,'lowest_distinct_500',180000]","[125000,'lowest_distinct_500',112500,100000]")
    s=once(s,"driver.write_bytes((TRAIN/driver.name).read_bytes())",'''expected='expected_batch = 16 if args.config_name == "sidney_visual_acceptance" else 32'
    original=(TRAIN/driver.name).read_text()
    assert original.count(expected)==1 and cfg.actor.global_batch_size==64 and cfg.actor.micro_batch_size==16
    driver.write_text(original.replace(expected,expected[:-2]+'64'))''')
    s=once(s,'VisualSteeringSft182_joint_32_12','VisualSteeringSft185_joint_64_12')
    s=once(s,"""    if sys.argv[1]=='fill' and READ(HERE/'active159.json')['part']==15:
        gate=HERE.parent/'review146/five182/armhalf182.py'
        subprocess.run([sys.executable,'-Bu',gate,'gate'],cwd=gate.parent,env=dict(os.environ,PYTHONPATH=''))
""",'')
    put('train142.py',s)
    # Preserve the sample-matched 100k snapshot even when it isn't the lowest loss.
    s=(folder/'storage159.py').read_text()
    s=once(s,'if s not in (200000, 180000)','if s not in (125000, 112500, 100000)')
    s=once(s,'selected = [200000, other, 180000]','selected = [125000, other, 112500, 100000]')
    s=once(s,'one loss per B32 update','one loss per B64 update')
    s=once(s,'if record["latest"] != 50000:', 'if record["latest"] != 125000:')
    put('storage159.py',s)

    # The old ExitStack left the first prefix patched when computing the
    # second microbatch. Close it after its backward, before the next forward.
    s=(folder/'gar_prefix130.py').read_text()
    s=once(s,'two-card B32 recipe','two-card B64 recipe')
    s=once(s,'worker.gradient_accumulation != 1','worker.gradient_accumulation != 2')
    s=once(s,'Expected one GAR B32 update','Expected GAR 185 B64 accumulation')
    s=once(s,"""    with ExitStack() as stack:
        def forward(batch):
            stack.enter_context(cache.batch(batch))
            return original(batch)

        stack.enter_context(patch.object(worker, "get_train_model_output", forward))
        yield""","""    with ExitStack() as micro:
        def forward(batch):
            micro.close()
            micro.enter_context(cache.batch(batch))
            return original(batch)

        with patch.object(worker, "get_train_model_output", forward):
            yield""")
    put('gar_prefix130.py',s)

    s=(folder/'gar_worker117.py').read_text()
    s=once(s,'        self.loss118 = []','        self.loss118 = []\n        self.partial185 = []')
    s=once(s,'self.micro_batch_size == 16 and self.gradient_accumulation == 1',
           '''self.micro_batch_size == 16 and self.gradient_accumulation == 2
        repeats = 1 if self.cfg.actor.get("fill159", False) else self.gradient_accumulation
        microstep = self.step117 * repeats + len(self.partial185)''')
    s=once(s,'                           self._rank, self.step117)','                           self._rank, microstep)')
    s=once(s,'        self.loss118.append(float(result[1]["loss"]))','''        # Metrics only. RLinf divides the differentiable loss by two itself.
        self.partial185.append(float(result[1]["loss"]))
        if len(self.partial185) < repeats:
            return result
        self.loss118.append(sum(self.partial185)/repeats)
        self.partial185.clear()''')
    s=once(s,'parent=self.cfg.actor.gar_parent, batch=len(keys))',
           'parent=self.cfg.actor.gar_parent, batch=2*repeats*len(keys), micro=len(keys), accumulation=repeats)')
    put('gar_worker117.py',s)

    s=(folder/'train142_worker.py').read_text()
    if s.count("'gar182-five'")!=2:
        raise ValueError('185 worker template')
    s=s.replace("'gar182-five'","'gar185-five'")
    s=once(s,"assert self.gradient_accumulation==1 and self.job117.name=='probe152'",
           "assert self.gradient_accumulation==2 and self.job117.name=='probe152'")
    s=once(s,'        before=time.monotonic()','        step=self.step117\n        before=time.monotonic()')
    s=once(s,'        stats=self.stats142','''        assert self.step117==step+1 and not self.partial185
        stats=self.stats142''')
    s=once(s,'        ckpt.save(self,save_path,step)','''        assert len(self.loss118)==500 and not self.partial185
        ckpt.save(self,save_path,step)''')
    put('train142_worker.py',s)

    s=(folder/'train142_check.py').read_text()
    lo=s.index('    report=[]')
    hi=s.index("    print('CHECK142'",lo)
    s=s[:lo]+'''    import numpy as np
    assert cfg.actor.global_batch_size==64 and cfg.actor.micro_batch_size==16
    report=[]
    for rank in range(2):
        it=iter(loader(cfg,2,rank)[0])
        for i in range(4):
            obs,act,n,keys=next(it)
            a=torch.as_tensor(act,dtype=torch.float32)
            assert a.shape==(16,160,32) and torch.isfinite(a).all()
            mask=torch.from_numpy(targets(sample.catalog,np.asarray(keys),cfg.actor.seed,rank,i))
            valid=torch.arange(160)[None,:]<torch.as_tensor(n)[:,None]
            assert not mask[~valid].any()
            assert np.array_equal(sample.catalog[1][keys],n)
            assert mask[:,:,[0,7,6,13]][sample.catalog[0][keys]==2].all()
            _,kw=_cast_forward_inputs(torch.bfloat16,data=(obs,a.view(torch.int32),n,mask))
            assert torch.equal(kw['data'][1].view(torch.float32),a)
            assert list(map(int,keys))==[sample.index(j) for j in range(rank+i*32,(i+1)*32,2)]
            report.append(dict(rank=rank,microstep=i,known=int(mask.sum()),valid=int(valid.sum())))
''' +s[hi:]
    put('train142_check.py',s)

    for filename,text in edits.items():
        filename.write_text(text)


if __name__=='__main__':
    import sys
    patch(sys.argv[1])
