"""Make the immutable GAR 187 100k dataset supplement from published-scope assets."""
from model192 import Q,H,panel,ROOT,repo,datarepo,read,write,dig,sha,host,session,verify,retry
from modelscope.hub.api import HubApi,ModelScopeConfig
import os,json,hashlib,zipfile,time,sys,base64,fcntl,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
M=Q.parent;F=M/'five182';R=M/'work187';W=M/'work188';A=H/'astra187'
g=M.parent;main=g/'main187-joint-64-12'
U=A/'v2/serial187/ten-mid-gar187-five-100000'
J=H/'pi187/joint185';stage=ROOT/'dataset'
prefix='evaluation/gar187-100k/'
def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()if k not in ('host','ip','pid','workspace','usage','input_sha','prompt_sha','service','hostname','endpoint','user','username','port','address','socket','source_ip','cwd','folder','path','gpu','device')}
    if isinstance(v,list):return [clean(x) for x in v]
    if isinstance(v,str):
        for r,s in [('/data2/','DATA2'),('/data/','DATA'),('/home/','HOME')]:
            v=v.replace(r+Path.home().name,'$GAR_'+s)
        if '/tmp/' in v or v.startswith('/dev/'):return None
    return v
def checked(s):
    if re.search(r'(?i)PRIVATE KEY|bearer +\S+|sk-[A-Za-z0-9_-]{20,}|/home/[^ ]+/\.|password\s*=|auth\.json|access_token|C:\\+Users|'+re.escape(Path.home().name),s):raise ValueError('private string')
    return s
def blob(obj):
    return checked(json.dumps(clean(obj),ensure_ascii=False,allow_nan=False,separators=(',',':'))).encode()
def field(d,ks):return {k:d[k]for k in ks.split()if k in d}
def archive(name,contents):
    f=stage/name
    if f.exists():return
    tmp=f.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for k,p in contents():
            assert k not in z.NameToInfo and not k.startswith('/')and '..'not in k
            if isinstance(p,Path):
                assert p.is_file()and p.suffix in ['.npz','.npy']
                z.write(p,k)
            else:
                if k.endswith('.png'):assert p.startswith(b'\x89PNG')
                z.writestr(k,p)
    tmp.replace(f)
    print(name,f.stat().st_size,flush=True)
def samples():
    assert read(J/'population.json')['episodes']==2981
    for k in ('lengths.npy','catalog.npy','draws64.npy'):
        yield k,J/k
    for k in ('draws64.json','population.json','dense158/manifest159.json'):
        yield k,blob(read(J/k))
    for k in ('events187.npy','frames187.npy'):yield k,main/k
    hist=read(Path('/data')/Path.home().name/'models/cabinet-clean-192/gar187-five/checkpoint-loss-history.json')
    hist={k:v for k,v in hist.items()if int(k)<=100000}
    assert len(hist)==200
    yield 'checkpoint-loss-history.json',blob(hist)
    for k in ('result.json','result.npz','three.json','paired-report.json'):
        yield 'scores/'+k,panel/k if k.endswith('npz')else blob(read(panel/k))
    if (R/'daily48.json').exists():yield 'daily48.json',blob(read(R/'daily48.json'))
def sources():
    items=list(main.glob('*.py'))
    for d,keys in [(R,'runner187 suite187 mid187 mid100 receipt187 three187 tokens187 lanes187 reviewlimit187 flex187 draw187 deck187'),(W,'trial190 short190 lesson189 receipt188 challenge188 idle188 trial189'),(A,'review10driver guided187 piguided187 pi_serve187 pack187 launch187 phys187'),(F,'half182 follow182 rollout182 halfroll182 steps182 rules182 space185 production185 train185 save185 prefix182 select182 world182')]:
        items+=[d/(key+'.py')for key in keys.split() if (d/(key+'.py')).is_file()]
    for x in items:
        try:
            body=checked(clean(x.read_text()));compile(body,x.name,'exec')
        except Exception:
            print('source audit',x.name,flush=True);raise
        yield str(x.relative_to(g)),body.encode()
def recorded(t):
    for part,cnt in [('autonomous',48),('reaction',48),('styles',[10,10,10,9,9][t]*3)]:
        rows=sorted((panel/part/str(t)).glob('*/*/result.json'))
        assert len(rows)==cnt,(part,t,len(rows))
        for file in rows:
            d=file.parent;r=read(file)
            assert r['complete']and r['checkpoint']==sha
            k=str(d.relative_to(panel))+'/'
            yield k+'result.json',blob(field(r,'seed task channel steps success limit scenes checkpoint text calls events complete'))
            yield k+'tape.npz',d/'tape.npz'
            if (d/'reaction.jsonl').stat().st_size:
                yield k+'reaction.jsonl',b''.join(blob(json.loads(line))+b'\n' for line in (d/'reaction.jsonl').read_bytes().splitlines() if line.strip())
    episodes=sorted(U.glob(str(t)+'-*-pi/result.json'))
    assert len(episodes)==48
    for file in episodes:
        r=read(file);d=file.parent
        assert r['revision']==sha and r['protocol']=='budget10' and r['calls']==len(r['history'])
        base='collaboration/'+d.name+'/'
        v=field(r,'t seed revision steps success protocol calls settle')
        v['history']=[]
        for j,h in enumerate(r['history']):
            r0=field(h,'version call start noise channel goals budget next executed chosen invalid direct autonomous_tail commit')
            r0['asked']=field(h['asked'],'decision style edits until draft')
            v['history'].append(r0)
            f=d/f'frame-{j:03d}.json'
            images=read(f)['images'];assert len(images)==4
            for i,img in enumerate(images):yield base+f'obs-{j:03d}-{i}.png',base64.b64decode(img,validate=True)
        yield base+'result.json',blob(v)
        yield base+'executed.npz',d/'executed.npz'
        for key in ('frame-*.npy','applied-*.npy','auto-*.npy'):
            for p in sorted(d.glob(key)):yield base+p.name,p
def tree(api,path):
    items=api.get_dataset_files(repo_id=datarepo,root_path=path,recursive=True,page_size=100)
    assert len(items)<100
    return {z['Path'].strip('/')[len(path):]:dict(bytes=int(z['Size']),sha256=z['Sha256']) for z in items if z['Path'].strip('/').startswith(path)and z.get('Type')!='tree'}
def make():
    stage.mkdir(exist_ok=True)
    assert len(read(panel/'paired-report.json')['rows'])==240 and read(panel/'done.json')['physics']==864
    archive('runtime.zip',sources)
    archive('sampling.zip',samples)
    for t in range(5):archive('physics-'+str(t)+'.zip',lambda:recorded(t))
    api=HubApi(endpoint=host)
    refs=[]
    for p,k,n in [('evaluation/gar182-100k/','hub182_pool.json',2713),('gar/185-recovery/','delta185.json',86),('gar/186-recovery/','delta186.json',124),('gar/187-recovery/','delta187.json',58)]:
        inventory=retry(tree,api,p)
        assert k in inventory
        retry(verify,'dataset',datarepo,p+k,inventory[k])
        refs.append(dict(path=p+k,trajectories=n,**inventory[k]))
    files={f.name:dig(f)for f in stage.glob('*.zip')}
    assert len(files)==7
    write(stage/'manifest.json',dict(model=repo,checkpoint_sha256=sha,draws_used=6400000,episodes=2981,starts=651034,sources=refs,archives=files))
    write(stage/'README.md',"""# GAR π187 at 100k

The original 100k panel has 864 physical rollouts and 48 follow pairs (188 generations). Each of five physics archives covers 48 autonomous, 48 privileged, 48 Astra + GAR trials and 27 or 30 style trials. Collaboration uses three reviews per observation and ten per episode. New 12-call experiments are separate. Use t and seed to pair runs. The order is drawer, handover, basket, two cans, scan.

The pool is the 182 base plus the 185, 186 and 187 supplements linked in manifest.json. Registered starts include 12 retired drawer entries. Use 651034 valid starts. The 125k draw table is unchanged, use the first 6.4 million draws at batch 64 for 100k. Follow predictions, comparison tables and the checkpoint history are bundled in sampling.zip. Local roots are removed. Resolve data by the original inventory and episode keys. The runtime archive includes training and evaluation source snapshots. Use the original RoboTwin assets and dependencies. Obtain the action expert in experts/multitask/gar187-h160-100000 under the model repository in the manifest. No account data or optimizer files are included.

Project index https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/pi187
""")
    for name in ('manifest.json','README.md'):files[name]=dig(stage/name)
    write(Q/'assets192-seal.json',dict(files=files,repo=datarepo,prefix=prefix))
    print(dig(Q/'assets192-seal.json')['sha256'],flush=True)
def publish(seal):
    assert __debug__ and ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    assert seal==dig(Q/'assets192-seal.json')['sha256']
    api=HubApi(endpoint=host)
    items=read(Q/'assets192-seal.json')['files']
    assert all(dig(stage/k)==v for k,v in items.items())
    def group(names):
        now=tree(api,prefix)
        assert all(k in items and v==items[k]for k,v in now.items())
        todo=[k for k in names if k not in now]
        if todo:
            files=[str(stage/k)for k in todo]
            assert set(api._prepare_upload_folder(files,prefix,allow_patterns=todo))=={(prefix+k,str(stage/k))for k in todo}
            api.upload_folder(repo_id=datarepo,repo_type='dataset',folder_path=files,path_in_repo=prefix,allow_patterns=todo,revision='master',max_workers=6,commit_message='GAR pi187 100k verified evaluation and runtime')
        now=tree(api,prefix)
        if any(k not in now for k in names):raise RuntimeError('tree pending')
        assert all(now[k]==items[k]for k in names)
    retry(group,[k for k in items if k.endswith('.zip')])
    retry(group,['manifest.json','README.md'])
    assert retry(tree,api,prefix)==items
    def confirm(k):
        retry(verify,'dataset',datarepo,prefix+k,items[k])
        print('read',k,flush=True)
    with ThreadPoolExecutor(6)as pool:list(pool.map(confirm,items))
    write(Q/'assets192-verified.json',dict(files=items,repo=datarepo,prefix=prefix,downloaded=len(items)))
if __name__=='__main__':
    with (Q/'assets192.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='stage':make()
        elif sys.argv[1]=='publish':publish(sys.argv[2])
