"""Freeze the official 187 100k inference milestone without modifying any rolling checkpoint."""
import os,sys,json,hashlib,requests,fcntl,shutil,time
from pathlib import Path
from modelscope.hub.api import HubApi,ModelScopeConfig
Q=Path(__file__).resolve().parent
H=Q.parents[1]/'handoff182'
panel=H/'pi187/mid100'
ROOT=Path('/data2')/Path.home().name/'gar187-mid100'
models=Path('/data')/Path.home().name/'models'
src=models/'protected-eval/gar187-five-mid-20270101/global_step_100000'
prefix='experts/multitask/gar187-h160-100000/'
repo='yutenjiNyamu/SidneyXie-pi05_robotwin-backup'
datarepo='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
host='https://www.modelscope.cn'
sha='fffd6172259d60b6b78f6d009b6505e7bf886fa6f20bdc831b512c68f6cd4b1e'
base='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
weight='actor/model_state_dict/full_weights.pt'
read=lambda p:json.loads(p.read_bytes())
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    data=x if isinstance(x,str) else json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==data,p.name
    else:p.write_text(data)
def dig(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
def session():
    s=requests.Session();s.trust_env=False;return s
def retry(fn,*args):
    for n in range(5):
        try:return fn(*args)
        except AssertionError:raise
        except Exception as e:
            print('retry',fn.__name__,type(e).__name__,flush=True)
            if n==4:raise RuntimeError(fn.__name__)from None
            time.sleep(3*(1+n))
def verify(kind,repo,key,spec):
    with session()as s,s.get(f'{host}/{kind}s/{repo}/resolve/master/'+key,stream=True,timeout=(20,140))as r:
        r.raise_for_status();h=hashlib.sha256();n=0
        for b in r.iter_content(8<<20):n+=len(b);h.update(b)
        assert dict(bytes=n,sha256=h.hexdigest())==spec,key
def index():
    with session()as s:
        r=s.get(host+'/api/v1/models/'+repo+'/repo/files',params=dict(Revision='master',Recursive='true'),timeout=60)
        r.raise_for_status()
        files={r['Path']:r for r in r.json()['Data']['Files']}
        assert files['model.safetensors']['Sha256']==base
        return {k[len(prefix):]:dict(bytes=v['Size'],sha256=v['Sha256']) for k,v in files.items()if k.startswith(prefix)and v['Type']!='tree'}
def make():
    assert src.resolve()==src and ROOT.resolve()==ROOT
    assert read(panel/'done.json')['sha256']==read(panel/'pinned.json')['sha256']==sha
    dr=ROOT/'model';dr.mkdir(exist_ok=True)
    if not (dr/weight).exists():
        (dr/weight).parent.mkdir(exist_ok=True,parents=True)
        os.link(ROOT/'protected/global_step_100000'/weight,dr/weight)
    policy=read(src/'size_policy.json')
    assert policy['step']==100000 and policy['update_scope']=='action_expert'
    for k in ['base_model','trained_from','gar_parent']:policy[k]=repo
    write(dr/'size_policy.json',policy)
    recipe=read(models/'cabinet-clean-192/gar187-five/recipe.json')
    assert recipe['name']=='gar187-five' and recipe['steps']==125000 and recipe['batch']==64
    recipe['parent']=repo
    recipe.update(snapshot_step=100000,training_windows=6400000,pool_episodes=2981,valid_starts=651034,data_repo=datarepo,original_horizon=125000,extended_horizon=200000)
    assert '/data/' not in str(recipe)
    write(dr/'recipe.json',recipe)
    rows=read(panel/'paired-report.json')['rows']
    assert len(set((r[0],r[1])for r in rows))==len(rows)==240
    by_task=[[sum(int(r[i])for r in rows if r[0]==t)for i in (2,3,4)]for t in range(5)]
    assert by_task==[[41,44,44],[37,38,40],[31,35,31],[43,45,45],[37,38,37]]
    write(dr/'evaluation.json',dict(tasks=['drawer','handover','basket','two_cans','scan'],columns=['autonomous','privileged','astra_gar'],per_task=48,
          scores=by_task,columns_episodes=['task','seed','autonomous','privileged','astra_gar','calls','blocks_reviewed_three_times'],episodes=[r[:7]for r in rows],sha256=sha,follow=[29,48]))
    write(dr/'README.md',f"""# GAR π187 · RoboTwin · 100,000 updates

This intermediate inference checkpoint is the trainable action expert, not a complete base model. Use the original base model from the root of this repository, SHA-256 {base}. Set base_model, trained_from and gar_parent to that local backbone folder. Overlay the expert from {weight} using the GAR loader. Expert SHA-256 {sha}. The optimizer is not included.

Training used a global batch of 64, horizon 160, one denoising step, the 2,981-trajectory 187 pool (651,034 valid starts), 25% follow and a 125k learning-rate schedule. This snapshot precedes the 200k extension and excludes 188 recovery data. This is a milestone, not final checkpoint selection.

The same 240 task/seed pairs give autonomous 189, privileged reactive 200, Astra collaboration 197. Official first success. No extra terminal settling. The new short-prompt experiments are separate. This is an iterative development panel with training overlap.

Training and evaluation code and records are indexed at https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/pi187 . Dataset repository {datarepo}, evaluation/gar187-100k . See the 187 dataset inventory for the four training components.
""")
    paths=[weight,'size_policy.json','recipe.json','evaluation.json','README.md']
    files={f:dig(dr/f)for f in paths}
    assert files[weight]['sha256']==sha
    write(Q/'model192-seal.json',dict(repo=repo,prefix=prefix,base=base,files=files))
    return dr,files
def publish(seal):
    assert __debug__ and ModelScopeConfig.get_user_info()[0]=='yutenjiNyamu'
    assert dig(Q/'model192-seal.json')['sha256']==seal
    dr,files=make()
    api=HubApi(endpoint=host)
    for key,spec in files.items():
        current=retry(index)
        assert all(k in files and v==files[k] for k,v in current.items())
        if key not in current:
            print('upload',key,flush=True)
            api.upload_file(repo_id=repo,repo_type='model',path_or_fileobj=str(dr/key),path_in_repo=prefix+key,commit_message='GAR pi187 100k '+key)
        retry(verify,'model',repo,prefix+key,spec)
        print('read',key,flush=True)
    assert retry(index)==files
    write(Q/'model192-verified.json',dict(repo=repo,prefix=prefix,base=base,files=files,downloaded=len(files)))
if __name__=='__main__':
    with (Q/'model192.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='stage':
            make();print(dig(Q/'model192-seal.json')['sha256'],index())
        elif sys.argv[1]=='publish':publish(sys.argv[2])
