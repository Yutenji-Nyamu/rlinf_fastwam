"""Release identifiers for the two benchmark paths. No model, credentials or quota calls."""
from hashlib import sha256
import json
from pathlib import Path

R = Path(__file__).resolve().parent
W = R.parent / 'work188'
A = R.parents[1] / 'handoff182/astra187'
CLIENT = Path.home() / '.local/share/gar187/project190'
PROFILE = 'task-reobserve-v3-12-depth'
REVIEW = 'astra-gar/3.0.0'
NATIVE = 'astra-rpent/1.1.0'
LEGACY = 'astra-rpent/1.0.0'
LOCK = R / 'astra-lock193.json'
# Read source only. Keep the active account, launcher environment and usage out of the release.
SHARED = [(CLIENT, 'reviewer', 'edge189.py formats189.py lesson189.py reviewlimit187.py rpent187.py rpent_feedback.py')]
POLICY = {
    REVIEW: SHARED + [
        (R, 'control', 'reviewlimit187.py flex187.py'),
        (A, 'driver', 'review10driver.py bounded187.py guided187.py pack187.py'),
        (W, 'tools', 'trial192.py trial190.py sight192.py short190.py receipt188.py pack187.py challenge188.py')],
    NATIVE: SHARED + [(W, 'tools', 'native192.py native191.py pure188.py frames192.py rpc188.py')],
}

def current(out):
    return out.name.startswith('ten-') and out.name not in (
        'ten-mid-gar187-five-50000', 'ten-mid-gar187-five-100000')

def read(path):
    return json.loads(path.read_bytes())

def snapshot(version):
    hashes = {}
    for root, role, names in POLICY[version]:
        for name in names.split():
            hashes[role + '/' + name] = sha256((root / name).read_bytes()).hexdigest()
    if version == REVIEW:
        recipe = read(W / 'selected192.json')
        assert recipe == dict(profile=PROFILE, caps=[3, 12], variant=['brief','brief','grip','refine','brief'])
    else:
        worker = read(W / 'rpent-template188.json')['worker']
        hashes['tools/worker'] = sha256(worker.encode()).hexdigest()
        recipe = dict(capture='tool-boundary', controller='RPent', gar=False)
    return dict(version=version, recipe=recipe, sha256=hashes)

def pinned(version):
    active = snapshot(version)
    expected = read(LOCK)[version]
    if active != expected:
        changed = [k for k,v in active['sha256'].items() if expected['sha256'].get(k) != v]
        raise ValueError('Astra release changed, version before merging results: ' + str(changed))
    return active

def bind(out, save):
    path = out / 'astra-version.json'
    release = pinned(REVIEW)
    if path.exists():
        if read(path) != release:
            raise ValueError('Different Astra release in ' + out.name)
    else:
        save(path, release)

if __name__ == '__main__':
    for version in POLICY:
        print(version, len(pinned(version)['sha256']), 'sources match')
