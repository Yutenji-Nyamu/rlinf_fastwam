"""Recount GAR 182 from downloaded or locally staged terminal benchmark volumes. No policy runs."""
from pathlib import Path
import argparse, collections, csv, hashlib, io, json, zipfile
from protect import checksum, expected

here = Path(__file__).resolve().parent
tasks=['put_object_cabinet','handover_block','place_can_basket','place_cans_plasticbox','scan_object']
order=['normal','fast','careful','lift_high']
def check_model(root):
    step=json.loads((root/'size_policy.json').read_bytes())['step']
    filename={177500:'model-pre182.json',180000:'winner-files.json'}[step]
    info=json.loads((here/filename).read_bytes())
    assert len(info['files'])==5 and info['weight']==expected[step]
    for name,spec in info['files'].items():
        f=root/Path(name).relative_to(info['path'])
        assert f.stat().st_size==spec['bytes'] and checksum(f)==spec['sha256'],name
    return {'files':5, 'weights':expected[step]}

def check(root,partial=False):
    if not partial:assert len(list(root.glob('*.zip')))>=32
    results,ids={},{}
    summaries={}
    for f in sorted(root.glob('*-[0-9]*-*.zip')):
        task,ck,style=f.stem.split('-')
        ck=int(ck)
        assert task in tasks and ck in expected and style in (order if ck==177500 else ['normal'])
        key=(ck,task,style)
        assert key not in results
        with zipfile.ZipFile(f)as z:
            index=json.loads(z.read('index.json'))
            bank=json.loads(z.read('scenes.json'))
            meta=json.loads(z.read('condition.json'))
            assert len(index)==len(bank)==192 and meta['n']==192 and meta['task']==task and meta['style']==style
            by_seed={r['seed']:r for r in index}
            assert len(by_seed)==192 and set(map(str,by_seed))==set(bank)
            scene_hash=hashlib.sha256(z.read('scenes.json')).hexdigest()
            assert ids.setdefault(task,scene_hash)==scene_hash
            for seed,row in by_seed.items():
                prefix=str(seed)+'/'
                rec=json.loads(z.read(prefix+'result.json'))
                assert rec['task']==task and rec['seed']==seed and rec['text']==bank[str(seed)]['text']
                assert not rec['errors'] and rec['channel']==5+order.index(style) and rec['checkpoint']==expected[ck]
                assert row['volume']==f.name and row['folder']==prefix and row['ckpt']==ck and row['style']==style
                assert (row['success'],row['steps'],row['calls'])==(int(rec['success']),rec['steps'],len(rec['calls']))
                assert z.getinfo(prefix+'tape.npz').file_size and z.getinfo(prefix+'review.mp4').file_size
                z.getinfo(prefix+'reaction.jsonl')
            count=sum(r['success']for r in index)
            assert count==meta['success']
            results[key]=index
            summaries.setdefault(task,{})[str(ck)+'-'+style]=count
    if not partial:
        meta=json.loads((root/'benchmark.json').read_bytes())
        assert len(results)==30 and meta['rows']==5760 and len(meta['experiments'])==32
        assert meta['models']=={str(k):v for k,v in expected.items()}
        table=[r for key in sorted(results,key=lambda k:results[k][0]['volume'])for r in results[key]]
        assert meta['steps']==sum(r['steps']for r in table)
        assert meta['rgb_times']==sum(r['rgb_times']for r in table)
        assert [{k:str(v)for k,v in r.items()}for r in table]==list(csv.DictReader(io.StringIO((root/'cases.csv').read_text())))
        for name,record in meta['experiments'].items():
            assert Path(name).name==name and checksum(root/name)==record['sha256']
    with zipfile.ZipFile(root/'follow.zip')as z:
        done=json.loads(z.read('done.json'))
        assert set(done['checkpoints'])==set(expected) and done['outputs_per_ckpt']==3215 and done['groups']==778
        for ck in expected:
            assert len(json.loads(z.read(str(ck)+'.json'))['rows'])==778
            with zipfile.ZipFile(io.BytesIO(z.read(str(ck)+'.npz')))as a:assert len(a.namelist())==3215
    with zipfile.ZipFile(root/'sampling-final.zip')as z:
        assert len(json.loads(z.read('loss-through-200000.json')))==400
        assert json.loads(z.read('hub182_pool.json'))['starts']==599683
        assert len(json.loads(z.read('reuse.json'))['reuse'])==65
    if (root/'runtime185.zip').is_file():
        assert checksum(root/'runtime185.zip')==json.loads((here/'source-files.json').read_bytes())['sha256']
    overall={ck:sum(r['success']for (step,_,style),idx in results.items()if step==ck and style=='normal'for r in idx)
             for ck in expected if all((ck,t,'normal') in results for t in tasks)}
    winners=[k for k,n in overall.items() if n==max(overall.values())] if set(overall)==set(expected) else []
    pairs={}
    for ck in (180000,200000):
        shared=[t for t in tasks if (ck,t,'normal')in results and (177500,t,'normal')in results]
        changes=collections.Counter()
        for task in shared:
            selected={r['seed']:r['success']for r in results[177500,task,'normal']}
            for row in results[ck,task,'normal']:
                changes[row['success']-selected[row['seed']]]+=1
        pairs[ck]=dict(shared_tasks=shared,victories=changes[1],defeats=changes[-1],unchanged=changes[0])
    return dict(groups=len(results),episodes=192*len(results),complete=not partial,counts=summaries,
                overall_normal_out_of_960=overall,best_normal_by_count=winners,paired_vs_177500=pairs)
if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark',type=Path)
    parser.add_argument('--model',type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--partial',action='store_true')
    mode.add_argument('--when-ready',action='store_true',help='Server only, read all 30 sealed panels once the benchmark closes')
    args=parser.parse_args()
    if args.when_ready:
        import time
        deadline=time.monotonic()+36*3600
        while not (args.benchmark/'benchmark.json').exists():
            assert time.monotonic()<deadline
            time.sleep(120)
    result=check(args.benchmark,args.partial)
    if args.model:result['model']=check_model(args.model)
    if args.when_ready:
        assert len(result['overall_normal_out_of_960'])==3 and result['best_normal_by_count']
        f=here/'final-choice.json'
        partial=f.with_suffix('.part')
        partial.write_text(json.dumps(result,indent=2)+'\n')
        partial.replace(f)
    print(json.dumps(result,indent=2))
