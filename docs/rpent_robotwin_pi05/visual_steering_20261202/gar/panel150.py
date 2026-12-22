"""Extra paired evaluations on the current 48k and its unguided 50k parent.
Use the existing one-step simulator, independent outcomes and usual 192 scenes."""
from pathlib import Path
import json,os,sys,tempfile,hashlib
H=Path(__file__).resolve().parent
G=H.parent
OPS=G.parents[2]/'ops'
def read(f):return json.loads(f.read_bytes())
def run(which,live):
    assert which in ('expert','fixed')
    raw=which=='expert'
    original=G/'eval148'
    source=G/'raw150eval' if raw else original
    sys.path.insert(0,str(source))
    from eval142 import bind
    a,group=bind(OPS)
    if raw:
        from raw150 import adapt_raw
        import gar_policy119 as policy
        adapt_raw(policy)
    cp=Path(read(G/'finished.json')['raw'])
    if not raw:cp=cp.parents[2]/'gar143-one/checkpoints/global_step_48000'
    meta=read(cp/'size_policy.json')
    assert meta['gar_guided']==(not raw) and meta['step']==(50000 if raw else 48000)
    if raw:policy.check_raw150(cp)
    order=[0,5,4]if raw else [1,2,3,4]
    previous=G/'one-selection143'
    front=G/'one-selection149front'
    out=G/('one-selection150'+which)
    assert os.environ.get('GAR_FRESH_DISPLAY')!='1' and os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    with tempfile.TemporaryDirectory()as tmp:
        if not live:out=Path(tmp)
        else:out.mkdir()
        specs={k:dict(a.candidate(cp,out,'reactive' if k==5 else f'guided-k{k}'),budget=min(k,4),channel=k) for k in order}
        _,bank=a.q.cohort('formal',specs[order[0]]['label'])
        bankset=set(bank['seeds'])
        assert len(bankset)==192 and a.q.CARDS==(5,6)
        base=next(previous.glob('rollouts/*guided-k0-48000-*/formal/A'))
        assert bankset=={int(x.name[5:])for x in base.glob('seed-*')}
        assert read(front/'overall.json')['n']==192
        work=out/('runtime-'+str(meta['step']))
        cfg=group.plan(work,cp,bank['seeds'],order,1,None,specs)
        group.save(out/'candidates-all.json',list(specs.values()))
        assert [e['budget'] for e in cfg['entries']]==order and [len(l)for l in cfg['lanes']]==[24]*8
        for k in order:
            text=(work/f'k{k}/episode119.py').read_text()
            assert 'denoising_steps=1,' in text and 'Decoded GAR target changed' not in text
            assert ('from verify148 import Controller'in text)==(k==5)
            assert 'review142' in text or 'record142' in text
        print('EVAL150',which,live,len(bankset),order,flush=True)
        if not live:return
        group.execute(work,cfg,str(OPS))
        result=[]
        for e in cfg['entries']:
            k=e['budget']
            d=Path(e['out'])
            score=read(d/'verified.json')
            assert score['n']==192 and sum(score['actual_counts'])==score['calls']
            assert sum(score['actual_counts'][min(4,k)+1:])==0
            assert (k==0 or sum(score['actual_counts'][1:]) or k==5)
            for seed in bankset:
                case=d/f'seed-{seed}'
                assert (case/'review142.mp4').stat().st_size>0 and (case/'executed142.npz').stat().st_size>0
                assert read(case/'initial.json')['goal']==read(base/case.name/'initial.json')['goal']
            result.append(dict(mode=specs[k]['mode'],**score))
        if raw:
            for card in (5,6):
                assert 'RAW150 strict 50k, marker=0' in (work/f'server-{card}.log').read_text(errors='replace')
        else:
            for item in result:
                ref=next(previous.glob('rollouts/*'+item['mode']+'-48000-*/formal/A'))
                prior=set(read(ref/'verified.json')['failed'])
                current=set(item['failed'])
                item['vs_previous']=dict(rescued=sorted(prior-current),lost=sorted(current-prior))
        group.save(out/'overall.json',dict(arm=which,groups=len(order),episodes=192*len(order),rows=result))
        print('RESULT150',which,[r['success']for r in result],flush=True)

if __name__=='__main__':
    assert sys.argv[1]in ('plan','start')
    run(sys.argv[2],sys.argv[1]=='start')
