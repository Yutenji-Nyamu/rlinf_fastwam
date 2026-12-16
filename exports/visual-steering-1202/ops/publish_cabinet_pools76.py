"""Publish one verified drawer pool snapshot. Keep the 261214 release and weights untouched."""
import sys, json, time, hashlib, os
from pathlib import Path
import requests
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import OWNER, HUB, B, RELEASE, write, digest, place
from publish_cabinet_regrasp_pools import REPO, STAGE as OLD, read, GIT
from publish_size_subtasks import portable_parquet, VIEW_COLUMNS

PRIORITY=B/'size-ranking-1207/cabinet-priority'
ITERATION=PRIORITY/'iteration75'
QA=PRIORITY/'qa76'
TITLES={'placement75':'放置纠偏','retry75':'重抓迭代','prevent75':'防推落'}
VERSION='iterations/261216'
HOST=f'{HUB}/datasets/{REPO}'
HTTP=requests.Session()
HTTP.trust_env=False

def remote():
    base=f'{HUB}/api/v1/datasets/'
    meta=HTTP.get(base+REPO,timeout=45)
    meta.raise_for_status()
    ident=meta.json()['Data']['Id']
    assert str(ident)=='245442'
    files={}
    page=1
    while True:
        res=HTTP.get(f'{base}{ident}/repo/tree',params=dict(Revision='master',Root='/',Recursive='True',PageNumber=page,PageSize=100),timeout=60)
        res.raise_for_status()
        batch=res.json()['Data']['Files']
        files.update({r['Path'].strip('/'):r for r in batch if r['Type'] not in ('tree','dir')})
        if len(batch)<100:break
        page+=1
    return files

def prepare(phase,tree):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    src=ITERATION/phase
    record=read(QA/f'{phase}.json')
    assert record['phase']==phase and record['collection']==read(src/'collection.json')
    adopted=record['collection']['passed']
    assert adopted and all(v['prefix_error']<1e-5 for v in record['episodes'])
    assert record['identical_rgb']==3*record['recovery_frames']
    assert all(x==dict(raw=16,critical=32,recovery=48)for x in record['sample_ratios'])
    pool=read(src/'manifest.json')
    assert len(pool['raw'])==len(pool['critical'])==50
    assert len(pool['recovery'])==len(record['episodes'])
    store=RELEASE/f'drawer-261216-{phase}'
    rel=VERSION+'/'+phase
    root=store/rel
    expected=read(OLD/'manifest.json')
    shared=[]
    for line in (OLD/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1)
        if name.startswith('raw/') and name.endswith('.parquet'):
            assert tree[name]['Sha256']==sha
            shared.append(line)
    assert len(shared)==50
    for k in ('raw','critical'):
        for i,row in enumerate(pool[k]):
            assert row['scene']==expected['raw'][i]['scene']
            row['root']='raw'
    assert pool['raw']==expected['raw']
    if phase!='placement75':assert pool['critical']==expected['critical']
    source=src/'recovery'
    for name in ('episodes.jsonl','episodes_stats.jsonl','info.json','tasks.jsonl'):
        place(source/'meta'/name,root/'recovery/meta'/name)
    total=0
    for i,row in enumerate(pool['recovery']):
        assert Path(row['root'])==source and row['offset']==total
        row['root']=rel+'/recovery'
        name=f'data/chunk-000/episode_{i:06d}.parquet'
        out=root/'recovery'/name
        orig=portable_parquet(source/name,out,source)
        saved=pq.ParquetFile(out).read()
        assert saved.select(orig.column_names).equals(orig) and digest(source/name)==digest(out)
        for col in VIEW_COLUMNS:
            binary=pc.struct_field(saved[col],'bytes')
            assert binary.null_count==0 and pc.min(pc.binary_length(binary)).as_py()>0
            assert all(not p or not Path(p).is_absolute() for p in pc.struct_field(saved[col],'path').to_pylist())
        a=f'annotations/episode_{i:06d}.json'
        ann=read(source/a)
        assert ann['success'] and ann['seed']==record['episodes'][i]['seed'] and ann['spans']==row['spans']
        assert len(saved)==ann['stop'] and row['spans'][0][0]==ann['prefix']
        total+=len(saved)
        write(root/'recovery'/a,{k:v for k,v in ann.items()if k not in ('source','options')})
    assert total==record['recovery_frames']
    write(root/'manifest.json',pool)
    write(root/'verified.json',dict(phase=phase,counts=record['totals'],episodes=record['episodes'],new=adopted,
                                    horizon=50,sampler=dict(raw=1,critical=2,recovery=3),images=total*3))
    (root/'shared-raw.sha256').write_text('\n'.join(shared)+'\n')
    (root/'read_pools.py').write_text("""from pathlib import Path
import json
def windows():
    import pyarrow.parquet as pq
    path=Path(__file__).resolve().parent
    repo=path.parents[2]
    pools=json.loads((path/'manifest.json').read_bytes())
    for key,rows in pools.items():
        offset=0
        for i,row in enumerate(rows):
            source=repo/row['root']
            assert source.is_relative_to(repo) and '..' not in source.parts
            n=pq.ParquetFile(source/f'data/chunk-000/episode_{i:06d}.parquet').metadata.num_rows
            assert row['offset']==offset and all(0<=a<b<=n for a,b in row['spans'])
            offset+=n
            row['root']=str(source)
    return pools
if __name__=='__main__':
    pools=windows()
    print({k:sum(b-a for r in rows for a,b in r['spans']) for k,rows in pools.items()})
    Path('windows.json').write_text(json.dumps(pools,indent=2)+'\\n')
""")
    titles=TITLES[phase]
    cut='持物搬运、对准、松爪' if phase=='placement75' else '接近夹持、抬起'
    end='放置成功' if phase=='placement75' else '夹稳并抬升 12 厘米'
    (root/'README.md').write_text(f"""# 抽屉 · {titles} · 261216

本目录是独立三池快照。下载仓内的 `raw/` 和 `{rel}/`，保留相对目录，运行 `python {rel}/read_pools.py` 即可在工作目录生成训练用 windows.json。仓库根目录的旧版清单保持原样。

|池|内容|可选起点|抽样比例|
|---|---|---:|---:|
|raw|官方 clean 完整示教 50 条|13460|1|
|critical|上述示教中的{cut}|{record['totals']['critical']}|2|
|recovery|{len(pool['recovery'])} 条恢复，共 {total} 步|{record['totals']['recovery']}|3|

本次新增种子为 {', '.join(map(str,adopted))}。按轨迹编号索引，同一场景可对应不同策略和接手点。恢复数据保存真实失败前段和成功后段，只有接手到{end}参与监督。每帧包含三路原生相机、动作和状态。区间为轨迹内左闭右开，越界部分不计损失。三次 B32 依次共抽 16、32、48 个窗口。恢复来源来自固定 192 局，建议同时报告排除来源场景的表现。

公开清单使用相对仓库根目录的路径。shared-raw.sha256 核对共享示教，SHA256SUMS 核对本目录。verified.json 列出监督区间和验收统计。沿用仓库根目录的 LICENSE 与原始示教来源记录。
[教师]({GIT}/ops/cabinet_teacher75.py) · [调度]({GIT}/inference/cabinet_route75.py) · [抽样]({GIT}/training/size_pools.py)
""",encoding='utf-8')
    objects=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    assert len(objects)==9+2*len(pool['recovery']),len(objects)
    for path in objects:
        assert path.suffix in {'.parquet','.json','.jsonl','.md','.sha256','.py'}
        if path.suffix!='.parquet':
            raw=path.read_bytes()
            if path.name=='shared-raw.sha256':
                for row in raw.splitlines():
                    name=row.split(b'  ',1)[1]
                    assert name.startswith(b'raw/data/chunk-000/') and b'..' not in name
                raw=raw.replace(b'raw/data/chunk-000/',b'')
            assert not any(k in raw for k in [b'/data/',b'/data2/',b'/home/',b'chenyiteng',b'password',b'token'+b'=']),path.name
    (root/'SHA256SUMS').write_text(''.join(digest(p)+'  '+p.relative_to(root).as_posix()+'\n'for p in objects))
    assert all(f.is_relative_to(root)and not f.is_symlink()for f in store.rglob('*')if f.is_file())
    import tempfile, subprocess
    with tempfile.TemporaryDirectory(dir=QA) as folder:
        scratch=Path(folder)
        (scratch/'raw').symlink_to(OLD/'raw',target_is_directory=True)
        (scratch/rel).mkdir(parents=True)
        for item in ('manifest.json','read_pools.py'):
            (scratch/rel/item).write_bytes((root/item).read_bytes())
        (scratch/rel/'recovery').symlink_to(root/'recovery',target_is_directory=True)
        subprocess.run([sys.executable,'-B',rel+'/read_pools.py'],cwd=scratch,check=True)
        check=read(scratch/'windows.json')
        for key in pool:
            for a,b in zip(check[key],pool[key],strict=True):
                a['root']=str(Path(a['root']).relative_to(scratch))
                assert a==b
    print('verified stage',phase,len(objects)+1,total,record['totals'],flush=True)
    return store,rel

def main(phase,publish):
    assert phase in TITLES and REPO==OWNER+'/RoboTwin-Put-Object-Cabinet-Regrasp-261214'
    api=HubApi(endpoint=HUB)
    assert ModelScopeConfig.get_user_info()[0]==OWNER and api.get_cookies(cookies_required=False)
    tree=remote()
    store,rel=prepare(phase,tree)
    files={p.relative_to(store).as_posix():p for p in store.rglob('*') if p.is_file()}
    assert not any(p.suffix in ('.pt','.bin','.safetensors') for p in files.values())
    if not publish:return
    for name,file in files.items():
        if name in tree:
            if file.suffix=='.parquet':assert tree[name]['Sha256']==digest(file)
            else:assert HTTP.get(HOST+'/resolve/master/'+name,timeout=45).content==file.read_bytes()
    if not set(files)<=set(tree):
        api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(store),max_workers=5,
                  commit_message=f'Drawer 261216: verified {phase} recovery episodes, critical spans and shared expert index')
    for i in range(6):
        tree=remote()
        if all(k in tree and int(tree[k]['Size'])==p.stat().st_size for k,p in files.items()):break
        time.sleep(4)
    for k,p in files.items():
        assert int(tree[k]['Size'])==p.stat().st_size,k
        if p.suffix=='.parquet':assert tree[k]['Sha256']==digest(p),k
    for k in ('README.md','manifest.json','SHA256SUMS','verified.json','read_pools.py'):
        name=rel+'/'+k
        assert HTTP.get(HOST+'/resolve/master/'+name,timeout=50).content==files[name].read_bytes(),k
    report=dict(url=HOST,folder=rel,files=len(files),shared_expert_sha256=50,
                recovery_sha256=sum(p.suffix=='.parquet'for p in files.values()),bytes=sum(p.stat().st_size for p in files.values()),
                manifest=digest(store/rel/'manifest.json'))
    write(QA/f'published-{phase}.json',report)
    print('finished',report,flush=True)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='publish')
