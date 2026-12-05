"""Publish the verified expert snapshot to the project's existing GitHub repository."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

REPO = 'Yutenji-Nyamu/rlinf_fastwam'
BRANCH = 'codex/visual-steering-sft-20261202'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def api(path, payload=None, method=None):
    command = ['gh', 'api', path]
    if method:
        command.extend(['--method', method])
    if payload is not None:
        command.extend(['--input', '-'])
    result = subprocess.run(command, input=json.dumps(payload).encode() if payload is not None else None,
                            capture_output=True, check=True, timeout=100)
    return json.loads(result.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--commit', required=True)
    a = p.parse_args()
    root = a.folder
    version = json.loads((root / 'manifest.json').read_bytes())['version']
    if version not in ('0.1.0','0.1.1'):raise ValueError('Unknown expert release version')
    tag = 'robotwin50-expert-visual-v' + version
    proof = json.loads((root / 'verification.json').read_bytes())
    bundle = root / (tag + '.zip')
    assert sha(bundle) == proof['bundle_sha256'] and len(proof['camera_checks']) == proof['tasks'] == 50
    assert api('user')['login'] == REPO.split('/')[0]
    repo = f'repos/{REPO}'
    assert api(f'{repo}/commits/{BRANCH}')['sha'] == a.commit
    assets = [bundle, root / 'example-place_bread_skillet-000000.parquet', root / 'example-marked.png', root / 'manifest.json', root / 'verification.json']
    if version == '0.1.1':
        assert len(proof['calibrated_target_checks']) == 7 and proof['reviewed'] == 2500
        assets.append(root / 'calibrated-targets.jpg')
    sums = {f.name: sha(f) for f in assets}
    checks = root / 'SHA256SUMS.txt'
    checks.write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
    assets.append(checks)
    size = {f.name: f.stat().st_size for f in assets}
    sums[checks.name] = sha(checks)
    assert max(size.values()) < 2**31
    title = 'RoboTwin50 expert visual and language annotations v' + version
    text = (f"50 tasks × 50 original expert trajectories. The release contains all {proof['episodes']:,} episode labels, demonstrated joint states and actions. "
            f"The reviewed split contains {proof['reviewed']:,} episodes and {proof['reviewed_frames']:,} training frames with instructions and visual targets. "
            + (f"The manifest identifies {len(proof['pending'])} pending episodes.\n\n" if proof['pending'] else
               "All 2,500 episodes are reviewed. This revision resolves the two clipped receiver surfaces and five bottle-motion trajectories from v0.1.0.\n\n") +
            'Download the main ZIP and the example Parquet to reproduce a complete three-camera trajectory. '
            'All other camera streams can be read from their original, revision- and SHA-pinned RoboTwin archives with the included `--download-native` option. '
            'Verification covers every frame index and action shape, plus a pixel-by-pixel reconstruction of all three cameras and the marked head view on one frame per task. '
            'The release contains official demonstrations and the derived stage and visual annotations. Online rollouts will be packaged separately.\n\n'
            f'[Reader and data layout](https://github.com/{REPO}/blob/{a.commit}/exports/visual-steering-1202/data/EXPERT_RELEASE.md) · '
            '[Original RoboTwin dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)')
    entries = api(f'{repo}/releases?per_page=100')
    existing = next((r for r in entries if r['tag_name'] == tag), None)
    release = existing or api(f'{repo}/releases', dict(tag_name=tag,target_commitish=a.commit,name=title,body=text,draft=True,prerelease=bool(proof['pending'])), 'POST')
    endpoint = f"{repo}/releases/{release['id']}"
    if release['target_commitish'] != a.commit:
        raise ValueError('Existing snapshot has a different source commit')
    for path in assets:
        for attempt in range(3):
            uploaded = {r['name']: r for r in api(endpoint + '/assets')}
            if path.name in uploaded:
                item = uploaded[path.name]
                assert item['state'] == 'uploaded' and item['size'] == size[path.name]
                assert item.get('digest') in (None, 'sha256:' + sums[path.name])
                break
            if not release['draft']:
                raise ValueError('Published snapshot lacks the expected asset')
            result = subprocess.run(['gh','release','upload',tag,str(path),'--repo',REPO], capture_output=True, timeout=360)
            if result.returncode and attempt == 2:
                raise RuntimeError(result.stderr.decode(errors='replace')[-650:])
            if result.returncode:
                time.sleep(5)
        print(path.name, size[path.name], flush=True)
    remote = api(endpoint + '/assets')
    assert {v['name'] for v in remote} == set(sums)
    for v in remote:
        assert v['state'] == 'uploaded' and v['size'] == size[v['name']]
        # A platform without asset digests still verifies against an authenticated remote download.
        if v.get('digest'):
            assert v['digest'] == 'sha256:' + sums[v['name']]
        else:
            raw = subprocess.check_output(['gh','api',f"{repo}/releases/assets/{v['id']}",'-H','Accept: application/octet-stream'],timeout=180)
            assert hashlib.sha256(raw).hexdigest() == sums[v['name']]
    if release['draft']:
        api(endpoint, dict(draft=False,prerelease=bool(proof['pending']),make_latest='false'), 'PATCH')
    live = api(f'{repo}/releases/tags/{tag}')
    assert not live['draft'] and live['published_at'] and api(f'{repo}/git/ref/tags/{tag}')['object']['sha'] == a.commit
    receipt=dict(url=live['html_url'], published=live['published_at'], commit=a.commit, assets=size, sha256=sums)
    (root / 'published.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
