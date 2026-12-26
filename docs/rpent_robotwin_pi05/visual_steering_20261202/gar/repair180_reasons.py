def extract(H):
    from pathlib import Path
    import json
    read=lambda p:json.loads(p.read_bytes())
    count=0
    output=[]
    for r in read(H/'matrix175.json')['records']:
        if int(r['label'].split('-')[4])!=90000:continue
        c=int(r['label'].split('-')[0][5:]);root=H/'rollouts'/r['label']/'formal/A'
        for f in sorted(root.glob('seed-*/result.json')):
            case=read(f)
            if case['native_success']:continue
            rec=dict(channel=c,seed=case['seed'],rejections=[])
            for row in map(json.loads,f.with_name('reaction.jsonl').read_bytes().splitlines()):
                if row['outcome']!='rejected':continue
                count+=1
                details=[]
                for a in row['attempts']:
                    b=dict(mode=a['mode'],reason=a.get('why'),metrics=a.get('metrics'))
                    if a.get('goals'):b['goals']=[[u['role'],u['slot']]for u in a['goals']]
                    details.append(b)
                rec['rejections'].append(dict(step=row['start'],route=row['decision']['route'],problem=row['decision']['reason'],details=details))
            output.append(rec)
    return dict(cases=output,total=count)
if __name__=='__main__':
    import json,collections
    from pathlib import Path
    Z=Path(__file__).resolve().parent
    raw=extract(Z.parents[1]/'handoff174/style-selection159')
    first=collections.Counter()
    all_reasons=collections.Counter()
    for c in raw['cases']:
        checks=c['rejections']
        for r in checks:
            all_reasons.update(d['reason']for d in r['details']if d['mode']=='guided')
        if not checks:continue
        why={d['reason']for d in checks[0]['details']if d['mode']=='guided'}
        assert len(why)==1
        first.update(why)
        solution=json.loads((Z/'repairs'/f"90000-{c['channel']}-{c['seed']}.json").read_bytes())[-1]
        assert checks[0]['step']==solution['cut'] and solution['ok'] and solution['hold']
    assert (len(raw['cases']),sum(first.values()),raw['total'],sum(all_reasons.values()))==(19,18,25,50)
    raw.update(first_rejection=first,candidates=all_reasons)
    (Z/'repair180_reasons.json').write_text(json.dumps(raw))
    print(first,all_reasons)
