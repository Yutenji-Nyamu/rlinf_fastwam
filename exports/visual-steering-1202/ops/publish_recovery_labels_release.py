"""Build the lightweight companion to the complete 100-episode ModelScope release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np

from package_recovery_snapshot import BASE, STAGE, DATA, dump, freeze, read, phase_rows
from publish_expert_release import REPO, BRANCH, api, sha

TAG='robotwin50-recoveries-v0.1.0'
OUT=DATA/'releases'/TAG
ASSET=OUT/(TAG+'.zip')
MS='https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries'


def numeric_episode(item):
    keys=('qpos_target14','action14','after_qpos_target14')
    run=Path(item['run']);cols={k:[] for k in keys};success=[]
    for phase in ('prefix_replay','teacher'):
        for step in phase_rows(run,phase):
            with np.load(run/'native_steps'/phase/step['arrays'],allow_pickle=False) as obs:
                for k in keys:cols[k].append(obs[k])
            success.append(step['episode_status']['eval_success'])
    assert success[-1] and not any(success[:-1])
    buf=io.BytesIO()
    np.savez_compressed(buf,**{k:np.stack(v) for k,v in cols.items()},native_success=np.asarray(success,bool))
    return item['task'],item['seed'],len(success),buf.getvalue()


def prepare():
    OUT.mkdir(exist_ok=True)
    record=OUT/'build.json'
    if record.is_file() and ASSET.is_file() and read(record)['sha256']==sha(ASSET):return read(record)
    proof=read(BASE/'results/recovery-release-verification-1207.json')
    physical=read(STAGE/'index.json'); assert physical['trajectories']==proof['episodes']==100
    sizes={(r['task'],r['seed']):r['frames'] for r in physical['episodes']}
    partial=ASSET.with_suffix('.partial')
    with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name in ('index.json','annotations.json','LICENSE','read_recovery_release.py','visual_guidance.py','README.md'):
            z.write(STAGE/name,name)
        for p in sorted((STAGE/'labels').glob('*/*.json.gz')):z.write(p,p.relative_to(STAGE))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for task,seed,n,data in pool.map(numeric_episode,freeze()):
                assert sizes[task,seed]==n
                z.writestr(f'states-actions/{task}/seed-{seed}.npz',data)
        z.write(BASE/'results/recovery-release-verification-1207.json','verification.json')
        z.write(BASE/'results/blocks-ranking-size-100062-4x4.png','examples/blocks-ranking-size-100062-4x4.png')
        z.writestr('GITHUB-CONTENTS.md','# Recovery labels, states and actions\n\n'
            'This ZIP contains all 100 episodes of labels, states, physical actions and native outcomes. '
            'Download each camera archive listed under episodes/ in index.json from the '
            '[complete independent ModelScope dataset]('+MS+') to render the marked three-camera examples offline.\n')
    partial.replace(ASSET)
    out=dict(episodes=len(sizes),frames=sum(sizes.values()),bytes=ASSET.stat().st_size,sha256=sha(ASSET))
    dump(record,out)
    return out


def publish():
    asset=prepare(); cloud=read(BASE/'results/modelscope-recovery-publication-1207.json')
    assert cloud['public'] and cloud['trajectories']==asset['episodes'] and cloud['frames']==asset['frames']
    assert api('user')['login']==REPO.split('/')[0]
    repo='repos/'+REPO
    commit=api(repo+'/commits/'+BRANCH)['sha']
    body=(f'100 genuine successful recoveries across 21 RoboTwin tasks. All {asset["frames"]:,} actions have aligned '
          'instructions, original and next states, and native outcomes. The ZIP contains the labels and numeric trajectories. '
          '35 episodes have an expert-pipeline review and 65 use execution-derived annotations.\n\n'
          f'[Download all three camera streams and the executed repair programs]({MS}).\n\n'
          f'SHA-256 of the ZIP: `{asset["sha256"]}`.')
    releases=api(repo+'/releases?per_page=100')
    release=next((r for r in releases if r['tag_name']==TAG),None)
    if release is None:
        release=api(repo+'/releases',dict(tag_name=TAG,target_commitish=commit,name='RoboTwin50 · Successful recoveries v0.1.0',
                    body=body,draft=True,prerelease=False,make_latest='false'),'POST')
    endpoint=repo+'/releases/'+str(release['id'])
    assets=api(endpoint+'/assets')
    if not any(a['name']==ASSET.name for a in assets):
        subprocess.run(['gh','release','upload',TAG,str(ASSET),'--repo',REPO],check=True,timeout=360)
    remote=next(a for a in api(endpoint+'/assets') if a['name']==ASSET.name)
    assert remote['state']=='uploaded' and remote['size']==asset['bytes']
    if remote.get('digest'):
        assert remote['digest']=='sha256:'+asset['sha256']
    else:
        import hashlib
        raw=subprocess.check_output(['gh','api',repo+'/releases/assets/'+str(remote['id']),'-H','Accept: application/octet-stream'],timeout=240)
        assert hashlib.sha256(raw).hexdigest()==asset['sha256']
    if release['draft']:api(endpoint,dict(draft=False,make_latest='false'),'PATCH')
    live=api(repo+'/releases/tags/'+TAG);assert not live['draft'] and live['published_at']
    receipt=dict(**asset,url=live['html_url'],published=live['published_at'],commit=api(repo+'/git/ref/tags/'+TAG)['object']['sha'])
    dump(BASE/'results/recovery-github-release-1207.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    if parser.parse_args().publish:publish()
    else:print(json.dumps(prepare()),flush=True)
