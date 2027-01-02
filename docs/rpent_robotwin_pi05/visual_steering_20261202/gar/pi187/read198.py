"""Activate an inventory only after authenticated catalog and public read-back checks."""
from weights198 import *
import requests
from relief198 import LIST, GROUPS

def check_model():
    api=HubApi(endpoint=EP)
    published=read(O/'model-published.json')
    before=read(O/'model.json')
    files=read(O/'weights.json')
    need(set(published)==set(files) and len(files)==6)
    catalog=retry(lambda:model(api))
    def confirm(key):
        run,step=key.split('/')
        item=published[key]
        f=MODELS/run/'checkpoints'/('global_step_'+step)/PT
        i,h=files[key]
        need(ident(f)==i and h==item['sha256'] and dig(f)==h)
        n=i[2]
        target=item['object']
        need(catalog[target]==[h,n] and [h,n] not in before.values())
        need(target==ROOT+RUNS[run][0]+'-'+step+'/'+PT)
        checked={}
        with requests.Session()as s:
            s.trust_env=False
            for name in ('README.md','size_policy.json'):
                other=target[:-len(PT)]+name
                body=(O/(RUNS[run][0]+'-'+step+'-'+name)).read_bytes()
                with s.get(EP+'/models/'+REPO+'/resolve/master/'+other,timeout=(15,75)) as response:
                    need(response.status_code==200 and response.content==body)
                checked[name]=sha(body)
            with f.open('rb')as fh:
                for pos in [0,(n-65536)//2,n-65536]:
                    fh.seek(pos);chunk=fh.read(65536)
                    with s.get(EP+'/models/'+REPO+'/resolve/master/'+target,stream=True,
                               headers={'Range':f'bytes={pos}-{pos+65535}'},timeout=(20,95))as response:
                        need(response.status_code==206 and response.headers['Content-Range']==f'bytes {pos}-{pos+65535}/{n}')
                        need(response.content==chunk)
                    checked[str(pos)]=sha(chunk)
        need(ident(f)==i)
        print(time.strftime('%T'),'verified',key,flush=True)
        return dict(item,readback=checked)
    with ThreadPoolExecutor(3)as pool:
        checked=dict(zip(files,pool.map(lambda k:retry(lambda:confirm(k)),files)))
    put(O/'model-verified.json',checked)


def check_data():
    from data198 import STAGE,BASE
    verified=read(O/'data-verified.json')
    need(verified==read(O/'data-plan.json'))
    f=STAGE/'restore.zip'
    need(dig(f)==verified['files'][f.name][0])
    with zipfile.ZipFile(f) as z:
        rec=json.loads(z.read('restore.json'))
    new=rec['new']
    present=set()
    for name,record in new.items():
        need(record==verified['files'][name] and dig(STAGE/name)==record[0])
        with zipfile.ZipFile(STAGE/name) as z:
            for path in z.namelist():
                h=sha(z.read(path))
                need(h not in present and rec['objects'][h]==[DS,BASE+'/'+name,path])
                present.add(h)
    existing=read(O/'existing.json')
    need(not present.intersection(existing) and len(present)==verified['added'])
    api=HubApi(endpoint=EP)
    for repo,entries in rec['sources'].items():
        prefix='' if repo==DS else 'gar-v1/put_object_cabinet-261221'
        if repo==DS:
            live=tree(api)
        else:
            need(repo=='yutenjiNyamu/RoboTwin-pi05-Evaluations-261214')
            live={v['Path']:[v['Sha256'],v['Size']] for v in api.get_dataset_files(repo,root_path=prefix,page_size=100) if v['Type'] not in ('tree','dir')}
        need(all(live[k]==record for k,record in entries.items()))
    for k,d in TREES.items():
        src=read(O/(k+'.json'))
        need(len(src)==len(rec['files'][k])==verified['stats'][k][0])
        for n,(i,h,_)in src.items():
            need(rec['files'][k][n]==h and ident(d/n)==i)
            if h not in present:
                need(existing[h]==rec['objects'][h])
                repo,key,_=existing[h]
                need(key in rec['sources'][repo])
        print(time.strftime('%T'),'verified',k,len(src),flush=True)


def activate(kind):
    need(kind in ('data','model'))
    inventories={k:dig(O/(k+'.json'))for k in (GROUPS[:-1] if kind=='data' else ['weights'])}
    require_seal=read(LIST)['archives']
    need(all(v==require_seal[k]for k,v in inventories.items()))
    if kind=='data':retry(check_data)
    else:check_model()
    stamp={'inventories':inventories,'verified':dig(O/(kind+'-verified.json'))}
    put(O/(kind+'-ready.json'),stamp)
    print(time.strftime('%T'),'ready',kind,flush=True)


if __name__=='__main__':
    kind=sys.argv[1]
    need(kind in ('data','model'))
    with (O/('read-'+kind+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(1440):
            if (O/('data-verified.json' if kind=='data'else 'model-published.json')).is_file():
                activate(kind)
                break
            time.sleep(8)
        else:raise RuntimeError('Waiting for verification')
