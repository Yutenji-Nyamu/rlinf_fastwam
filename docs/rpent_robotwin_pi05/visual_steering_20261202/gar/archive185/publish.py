"""Append only validated final evaluation files to the existing public 100k dataset."""
from pathlib import Path
import csv, fcntl, hashlib, io, json, os, re, sys, time, zipfile
import requests
from modelscope.hub.api import HubApi, ModelScopeConfig
from protect import expected, checksum

U=Path(__file__).resolve().parent
S=Path('/data2')/Path.home().name/'gar182-final-eval'
REPO='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
HUB='https://www.modelscope.cn'
ROOT='evaluation/gar182-final/'
tasks=['put_object_cabinet','handover_block','place_can_basket','place_cans_plasticbox','scan_object']
panels={f'{name}-{ck}-{style}.zip':(name,ck,style)
        for name in tasks for ck in expected
        for style in (['normal','fast','careful','lift_high'] if ck==177500 else ['normal'])}
fixed={
    'runtime185.zip':(U/'runtime185.zip','67c05430aa3fcda5eb4a316a9b55da32fb96e73c8f187a3c0d9b28289c3f7a2a'),
    'README.md':(U/'dataset.md','4cdc27394ae7e564c9af7e9074102233b716790fd22b53883b9408705c236520'),
    'follow.zip':(S/'follow.zip','6982e560d843b29bbaa63c1c60572a0ee0e5043ba460a50d07d0e617ed69b59c'),
    'sampling-final.zip':(S/'sampling-final.zip','7735158a8052f5b08df8972583499f71affc93436d6f77e44add76873fbad1b6')}
allowed=set(fixed)|set(panels)|{'benchmark.json','cases.csv'}
memo=U/'published-final.json'
def read(p):
    return json.loads(p.read_bytes())
def scrub(b):
    assert os.fsencode(Path.home().name) not in b
    assert not re.search(rb'(?i)/(data2?|home)/|bearer |ssh-rsa|password|api_key|access_token|token=|127\.0\.0\.1|[a-z]:[/\\]users[/\\]',b)
    return b
def validate_panel(name,info):
    task,ck,style=panels[name]
    assert (info['task'],info['ckpt'],info['style'],info['episodes'])==(task,ck,style,192)
    f=S/name
    assert f.resolve()==f and f.stat().st_size==info['bytes'] and checksum(f)==info['sha256']
    with zipfile.ZipFile(f)as z:
        bank=json.loads(scrub(z.read('scenes.json')))
        assert len(bank)==192 and all(s.isdigit()for s in bank)
        files={'panel.json','scenes.json','condition.json','index.json'}
        files|={k+'/'+p for k in bank for p in ['tape.npz','result.json','reaction.jsonl','review.mp4']}
        assert len(z.namelist())==len(files) and set(z.namelist())==files
        assert json.loads(scrub(z.read('panel.json')))['task']==task
        condition=json.loads(scrub(z.read('condition.json')))
        assert condition['task']==task and condition['style']==style and condition['n']==192
        rows=json.loads(scrub(z.read('index.json')))
        assert len(rows)==len({r['seed']for r in rows})==192
        assert sum(r['success']for r in rows)==condition['success']==info['success']
        for r in rows:
            k=str(r['seed'])
            o=json.loads(scrub(z.read(k+'/result.json')))
            assert o['task']==task and o['checkpoint']==expected[ck] and not o['errors'] and o['seed']==r['seed']
            assert str(o['text'])==bank[k]['text'] and int(o['success'])==r['success']
            scrub(z.read(k+'/reaction.jsonl'))
    return rows
def verify(url,sha):
    with session.get(url,stream=True,timeout=150) as r:
        r.raise_for_status()
        h=hashlib.sha256()
        for b in r.iter_content(8<<20):h.update(b)
        assert h.hexdigest()==sha
def publish(name,f,sha):
    assert name in allowed and f.resolve()==f and f.is_file() and f.stat().st_uid==os.getuid()
    assert checksum(f)==sha
    if name in receipt['files']:
        assert receipt['files'][name]['sha256']==sha
        return
    target=ROOT+name
    url=HUB+'/datasets/'+REPO+'/resolve/master/'+target
    for i in range(6):
        try:
            if target not in known:
                api.upload_file(repo_id=REPO,repo_type='dataset',path_or_fileobj=str(f),path_in_repo=target,
                                commit_message='GAR 182 terminal benchmark '+name)
                known.add(target)
            verify(url,sha)
            break
        except Exception as exc:
            if i==5:raise RuntimeError(type(exc).__name__+' '+name)from None
            time.sleep(8+10*i)
    receipt['files'][name]=dict(sha256=sha,bytes=f.stat().st_size,anonymous=True)
    tmp=memo.with_suffix('.pending')
    tmp.write_text(json.dumps(receipt,indent=2)+'\n')
    tmp.replace(memo)
    print(time.strftime('%F %T'),'verified',name,len(receipt['files']),flush=True)
if __name__=='__main__':
    if sys.argv[1:]!=['--publish-final-panels']:raise SystemExit('explicit benchmark set required')
    assert __debug__ and S.resolve()==S and len(allowed)==36 and len(panels)==30
    assert checksum(U/'pack.py')=='ab7fb32e8242c55eadf28b6e11367ba922cbb5d8faa5d398ef5d1967b07b803a'
    lock=(U/'pub.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prev=read(U.parent/'midarchive182/published-eval.json')
    assert prev['repo']==REPO and prev['version']=='evaluation/gar182-100k'
    assert len(prev['files'])==12 and all(i['anonymous']for i in prev['files'].values())
    assert ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    api=HubApi(endpoint=HUB)
    session=requests.Session();session.trust_env=False
    session.get(HUB+'/api/v1/datasets/'+REPO,allow_redirects=False,timeout=30).raise_for_status()
    known=set()
    for i in range(1,51):
        page=api.get_dataset_files(repo_id=REPO,page_number=i,page_size=100)
        known.update(e['Path'].strip('/')for e in page)
        if len(page)<100:break
    else:raise RuntimeError('remote listing truncated')
    assert 'evaluation/gar182-100k/hub182_pool.json'in known
    receipt=read(memo)if memo.exists()else dict(repo=REPO,version=ROOT.rstrip('/'),files={})
    assert receipt['repo']==REPO and receipt['version']==ROOT.rstrip('/') and set(receipt['files'])<=allowed
    for name,(f,sha)in fixed.items():publish(name,f,sha)
    indexed={}
    deadline=time.monotonic()+36*3600
    while True:
        sealed=read(U/'sealed.json')
        assert set(sealed)<=set(panels)|{'sampling-final.zip','follow.zip'}
        for name in sorted((set(sealed)&set(panels))-set(indexed)):
            indexed[name]=validate_panel(name,sealed[name])
            publish(name,S/name,sealed[name]['sha256'])
        if len(indexed)==30 and (U/'packed.json').exists():break
        assert time.monotonic()<deadline
        time.sleep(90)
    meta=read(U/'packed.json')
    assert meta['rows']==5760 and meta['experiments']==sealed and meta==read(S/'benchmark.json')
    rows=[r for name in sorted(indexed)for r in indexed[name]]
    csvbuf=io.StringIO()
    w=csv.DictWriter(csvbuf,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    assert csvbuf.getvalue().encode()==scrub((S/'cases.csv').read_bytes())
    for n in ['cases.csv','benchmark.json']:
        scrub((S/n).read_bytes())
        publish(n,S/n,checksum(S/n))
    assert set(receipt['files'])==allowed
    print('complete',len(receipt['files']),flush=True)
