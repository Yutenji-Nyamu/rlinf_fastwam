"""Publish the frozen recovery dataset and verify its anonymous public files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import tempfile
import zipfile

REPO='yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries'
BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
ROOT=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/releases')
STAGE=ROOT/'modelscope-recoveries-20261207'
URL='https://www.modelscope.cn/datasets/'+REPO


def read(p):return json.loads(p.read_bytes())


def file_sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def package_programs():
    frozen=read(ROOT/'recovery-freeze-20261207.json')
    out=STAGE/'provenance'/'successful-programs.zip'
    out.parent.mkdir(exist_ok=True)
    rows=[]
    with zipfile.ZipFile(out.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for item in frozen:
            run=Path(item['run']); folder=f"{item['task']}/seed-{item['seed']}"
            source=run/'teacher_program.executed.py'
            if not source.is_file():
                source=run/'teacher.py'
            row=dict(task=item['task'],seed=item['seed'],recorded_program=None,entry_geometry=None)
            if source.is_file():
                code=source.read_text(encoding='utf-8')
                # Only the accepted program is public. Keep runtime tokens and machine paths private.
                for raw in (str(run),str(run.parent)):
                    code=code.replace(raw+'/replay-entry-geometry.npz','replay-entry-geometry.npz')
                if re.search(r'(?:/home/|/data2?/chenyiteng|Bearer\s+[\w.-]{12,}|(?:ghp_|sk-)[A-Za-z0-9]{12,}|ms-[\da-f]{8}-)',code):
                    row['recorded_program']='available in server archive'
                else:
                    row['recorded_program']=folder+'/teacher.py'
                    row['program_record']=source.name
                    z.writestr(row['recorded_program'],code)
            geom=run/'replay-entry-geometry.npz'
            if geom.is_file():
                row['entry_geometry']=folder+'/replay-entry-geometry.npz'
                z.write(geom,row['entry_geometry'])
            rows.append(row)
        z.writestr('index.json',json.dumps(rows,indent=2))
    out.with_suffix('.tmp').replace(out)
    return dict(programs=sum(r['recorded_program']==f"{r['task']}/seed-{r['seed']}/teacher.py" for r in rows),
                entry_geometries=sum(bool(r['entry_geometry']) for r in rows))


def prepare():
    index=read(STAGE/'index.json');labels=read(STAGE/'annotations.json')
    if len(index['episodes'])!=len(labels['episodes']) or not index['episodes']:raise ValueError('Incomplete labels')
    by_case={(r['task'],r['seed']):r for r in labels['episodes']}
    for r in index['episodes']:
        l=by_case[r['task'],r['seed']]
        if r['frames']!=l['frames'] or (STAGE/r['path']).stat().st_size!=r['bytes'] or (STAGE/l['path']).stat().st_size!=l['bytes']:raise ValueError(r)
        r['annotation_source']=l['source'];r['labels_path']=l['path']
    index['annotation_sources']=labels['by_source']
    index['provenance']=package_programs()
    (STAGE/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    for src,name in [(BASE/'ops/MODELSCOPE_RECOVERY_CARD.md','README.md'),(BASE/'data/read_recovery_release.py','read_recovery_release.py'),
                     (BASE/'inference/visual_guidance.py','visual_guidance.py'),(ROOT/'modelscope-expert-v011/LICENSE','LICENSE')]:
        shutil.copyfile(src,STAGE/name)
    (STAGE/'examples').mkdir(exist_ok=True)
    shutil.copyfile(BASE/'results/blocks-ranking-size-100062-4x4.png',STAGE/'examples/blocks-ranking-size-100062-4x4.png')
    files=[p for p in STAGE.rglob('*') if p.is_file() and p.name!='SHA256SUMS']
    if any(p.suffix in ('.partial','.next','.tmp') for p in files):raise ValueError('Incomplete shard')
    known={r['path']:r['sha256'] for r in index['episodes']}
    lines=[]
    for p in sorted(files):
        rel=p.relative_to(STAGE).as_posix()
        if rel in known:sha=known[rel]
        else:sha=file_sha(p)
        lines.append(sha+'  '+rel)
    (STAGE/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
    return index


def public_tree(session):
    endpoint='https://www.modelscope.cn/api/v1/datasets/'
    meta=session.get(endpoint+REPO,timeout=30);meta.raise_for_status()
    dataset=meta.json()['Data']['Id'];found={}
    for page in range(1,40):
        resp=session.get(endpoint+str(dataset)+'/repo/tree',params=dict(Root='/',Revision='master',Recursive='True',PageNumber=page,PageSize=100),timeout=45)
        resp.raise_for_status();rows=resp.json()['Data']['Files']
        for r in rows:
            if r.get('Type') not in ('tree','dir'):found[r['Path'].strip('/')]=int(r['Size'])
        if len(rows)<100:break
    return found


def publication_client():
    from modelscope.hub.api import HubApi,ModelScopeConfig
    api=HubApi(endpoint='https://www.modelscope.cn')
    account=ModelScopeConfig.get_user_info()
    if not account or account[0]!=REPO.split('/')[0] or not api.get_cookies(cookies_required=False):
        raise RuntimeError('No cached publication session for the dataset owner')
    api.create_repo(REPO,repo_type='dataset',visibility='public',license='MIT',exist_ok=True)
    return api


def preupload():
    files=[p.relative_to(STAGE).as_posix() for p in (STAGE/'episodes').glob('*/*.zip')]
    if files:
        print(f'Uploading {len(files)} complete episode files',flush=True)
        publication_client().upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(STAGE),
            allow_patterns=files,max_workers=4,commit_message='Upload completed lossless episode archives')


def publish():
    import requests
    index=prepare()
    api=publication_client()
    expected={'SHA256SUMS':(STAGE/'SHA256SUMS').stat().st_size}
    for line in (STAGE/'SHA256SUMS').read_text().splitlines():
        name=line.split('  ',1)[1];expected[name]=(STAGE/name).stat().st_size
    api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(STAGE),max_workers=4,
                      commit_message='Publish physical failure prefixes and native-success corrections with three cameras')
    session=requests.Session();session.trust_env=False
    missing={}
    for i in range(6):
        found=public_tree(session);missing={n:sz for n,sz in expected.items() if found.get(n)!=sz}
        if not missing:break
        time.sleep(5)
    if missing:raise RuntimeError('Public file verification incomplete '+repr(list(missing)[:4]))
    samples=[]
    for source in ('expert_pipeline_reviewed','execution_derived'):
        case=min((r for r in index['episodes'] if r['annotation_source']==source),key=lambda r:r['bytes'])
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            local=Path(td)
            for name in [case['path'],case['labels_path']]:
                p=local/name;p.parent.mkdir(exist_ok=True,parents=True)
                with session.get(URL+'/resolve/master/'+name,stream=True,timeout=(25,100)) as resp:
                    resp.raise_for_status()
                    with p.open('wb') as out:
                        for chunk in resp.iter_content(1<<20):out.write(chunk)
                if p.stat().st_size!=expected[name]:raise ValueError('Public download length differs')
            with (local/case['path']).open('rb') as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(1<<20),b''):h.update(block)
                if h.hexdigest()!=case['sha256']:raise ValueError('Remote checksum mismatch')
            import sys
            sys.path.insert(0,str(STAGE))
            from read_recovery_release import read_frame
            for i in sorted({0,case['prefix_frames'],case['frames']-1}):
                row=read_frame(local,case['task'],case['seed'],i)
                if (row['state'].shape!=(14,) or row['action'].shape!=(14,) or not row['instruction']
                    or any(row['raw'][c].ndim!=3 for c in ('head','left_wrist','right_wrist'))
                    or (i==case['frames']-1 and row['native_success_after_action'] is not True)):raise ValueError((case,i))
            samples.append(dict(task=case['task'],seed=case['seed'],frames=case['frames'],source=source,sha256=case['sha256']))
    receipt=dict(public=True,url=URL,verified_files=len(expected),bytes=sum(expected.values()),trajectories=index['trajectories'],
                 tasks=len(index['tasks']),frames=index['frames'],prefix_frames=index['prefix_frames'],repair_frames=index['repair_frames'],
                 annotation_sources=index['annotation_sources'],provenance=index['provenance'],anonymous_downloads=samples)
    (BASE/'results/modelscope-recovery-publication-1207.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--publish',action='store_true');group.add_argument('--preupload',action='store_true')
    a=parser.parse_args()
    if a.preupload:preupload()
    elif a.publish:publish()
    else:prepare()
