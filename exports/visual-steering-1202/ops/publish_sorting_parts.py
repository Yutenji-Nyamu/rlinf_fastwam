"""Back up complete 140/192 inference weights using the Hub's parallel file upload."""
import hashlib
import shutil
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from modelscope.hub.api import HubApi,ModelScopeConfig
from modelscope_archive import B,HUB,OWNER,digest,write
from publish_sorting_ties import SPECS,REPO,STAGE,prepare
from size_official_cohort import read

def main():
    api=HubApi(endpoint=HUB)
    if ModelScopeConfig.get_user_info()[0]!=OWNER:raise RuntimeError('Incorrect owner')
    prepare()
    stage=B/'size-ranking-1207/parts-140-public';stage.mkdir(exist_ok=True)
    http=requests.Session();http.trust_env=False
    url=HUB+'/models/'+REPO
    def tree():return {r['Path']:r for r in api.get_model_files(REPO,recursive=True,use_cookies=False) if r['Type'] not in ('dir','tree')}
    before=tree()
    assert before['model.safetensors']['Sha256']=='9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3'
    small=SPECS[0][1];large=SPECS[1][1];folder=stage/large
    shutil.copytree(STAGE/small,stage/small,dirs_exist_ok=True);folder.mkdir(parents=True,exist_ok=True)
    for name in ('README.md','size_policy.json','evaluation.json'):shutil.copyfile(STAGE/large/name,folder/name)
    card=folder/'README.md';card.write_text(card.read_text().replace('The file contains','The restored file contains').replace('From the [inference checkout]', 'Run `python restore_sorting_expert.py` in this folder to reconstruct the original full_weights.pt and verify its SHA-256.\n\nFrom the [inference checkout]'))
    shutil.copyfile(B/'backup/restore_sorting_expert.py',folder/'restore_sorting_expert.py')
    original=STAGE/large/SPECS[1][2]
    block=128<<20;amount=original.stat().st_size
    (folder/'parts').mkdir(exist_ok=True)
    def pack(i):
        target=folder/'parts'/f'{i:04}.bin';size=min(block,amount-i*block)
        if not target.is_file():
            with original.open('rb') as f:f.seek(i*block);data=f.read(size)
            n=len(data)//4*4
            shuffled=np.frombuffer(data[:n],np.uint8).reshape(-1,4).T.copy().tobytes()+data[n:]
            tmp=target.with_suffix('.part');tmp.write_bytes(zlib.compress(shuffled,1));tmp.replace(target)
        return dict(path=target.relative_to(folder).as_posix(),sha256=digest(target),bytes=target.stat().st_size)
    with ThreadPoolExecutor(8) as ex:parts=list(ex.map(pack,range((amount+block-1)//block)))
    summary=read(folder/'evaluation.json')
    write(folder/'parts.json',dict(weight=SPECS[1][2],sha256=summary['sha256'],bytes=amount,parts=parts))
    # Validate reconstruction from a separate directory. Keep only transport artifacts in the upload tree.
    check=B/'size-ranking-1207/sorting-restore-140';check.mkdir(exist_ok=True)
    for name in ('parts','parts.json'):
        if not (check/name).exists():(check/name).symlink_to(folder/name)
    sys.path.insert(0,str(B/'backup'))
    from restore_sorting_expert import restore
    restored=restore(check)
    assert digest(restored)==summary['sha256']
    print('Verified full reconstruction',amount,len(parts),sum(r['bytes'] for r in parts),flush=True)
    live=http.get(url+'/resolve/master/README.md',timeout=60);live.raise_for_status()
    header='## Sorting policies on the 192-scene cohort'
    origin=live.content.decode('utf-8').split(header)[0].rstrip()
    (stage/'README.md').write_text(origin+'\n\n'+header+'\n\n'+(STAGE/'README.md').read_text().split(header,1)[1].lstrip())
    # Publish the small prompt immediately while the large checkpoint is transferring.
    api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage/small),path_in_repo=small,max_workers=4,commit_message='Add verified 256-row sorting prompt (140/192)')
    print('Prompt published',flush=True)
    api.upload_folder(repo_id=REPO,repo_type='model',folder_path=str(stage),max_workers=24,commit_message='Back up full 46k action expert and document both 140/192 policies')
    after=tree()
    for k,v in before.items():
        if k!='README.md' and not any(k.startswith(s+'/') for s in (large,small)):
            assert after[k]['Size']==v['Size'] and after[k].get('Sha256')==v.get('Sha256')
    for f in stage.rglob('*'):
        if not f.is_file():continue
        key=f.relative_to(stage).as_posix();remote=after[key]
        assert int(remote['Size'])==f.stat().st_size
        if remote.get('Sha256'):assert remote['Sha256']==digest(f),(key,remote['Sha256'])
        else:
            r=http.get(url+'/resolve/master/'+key,timeout=60);r.raise_for_status();assert hashlib.sha256(r.content).hexdigest()==digest(f)
    for rel in [small+'/size_prompt.pt',large+'/'+parts[len(parts)//2]['path']]:
        with http.get(url+'/resolve/master/'+rel,headers={'Range':'bytes=0-255'},stream=True,timeout=60) as r:
            r.raise_for_status()
            with (stage/rel).open('rb') as fp:assert next(r.iter_content(256))==fp.read(256)
    rows=[]
    for _,sub,rel,title in SPECS:
        v=read(stage/sub/'evaluation.json');rows.append({k:v[k] for k in ('title','folder','file','bytes','sha256','success','n','cohort_sha256')})
    write(B/'public/size-sort-modelscope-ties.json',dict(repo=REPO,models=rows,parts=len(parts),transport_bytes=sum(r['bytes'] for r in parts),original_file_reconstructed_and_verified=True,verified_remote_parts=len(parts),anonymous_range_verified=True))
    print('Public verification complete',flush=True)
if __name__=='__main__':main()
