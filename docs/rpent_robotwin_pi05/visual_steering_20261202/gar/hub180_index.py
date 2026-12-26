"""Produce the GAR 174 release index from model and group digests.

The default is a static artifact index and never claims upload completion.
Use --verify after the publishing workers have produced both full receipts.
"""
import argparse
import json
from pathlib import Path


def read(file):
    return json.loads(file.read_bytes())


def emit(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


TAG = "gar174-h100-90k-complete-20261226"
SOURCE = "https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar174-h100-90k-complete-20261226"
CATALOG = "https://www.modelscope.cn"
VERIFIED_MATERIAL = {
    "groups.json": {
        "bytes": 3734,
        "sha256": "3fc5a0266288db2d9b442a4c6a8894e2bfe063c535b2f448efa1bed9cc82e79a"
    },
    "README.md": {
        "bytes": 1573,
        "sha256": "79a0b5a85978075e20b4f5b5fe44684bc0107efaf5ff6825efa27284ce004c0f"
    }
}


def main(evidence, target, verify):
    pool = read(target / 'hub180_pool.json')
    groups = read(target / 'hub180_groups.json')
    weights = read(evidence / 'model-pre180.json')
    base = f"{CATALOG}/datasets/{pool['repo']}"
    model = f"{CATALOG}/models/{weights['repo']}"
    path = groups['version']
    primary = {n:r for n,r in groups['rows'].items() if n.startswith('gar174-90000-')}
    assert len(primary) == 4 and len(groups['rows']) == 12 and groups['done']
    assert all(r['n'] == 192 for r in groups['rows'].values())
    assert sum(r['success'] for r in primary.values()) == 749
    bundle = {**groups['rows'], groups['follow']['name']: groups['follow'], **VERIFIED_MATERIAL}
    datafiles = {n:dict(sha256=r['sha256'], bytes=r['bytes'], url=f"{base}/resolve/master/{path}/{n}") for n,r in bundle.items()}
    expert = {n:dict(**r, url=f"{model}/resolve/master/{n}") for n,r in weights['files'].items()}
    assert len(datafiles) == 15 and len(expert) == 5
    index = dict(tag=TAG, source=SOURCE, task=groups['task'], horizon=groups['horizon'],
                 max_steps=groups['limit'], denoise=groups['denoise'], style_cfg=1,
                 checkpoint_step=90000, expert_sha256=weights['weight'],
                 base_sha256=weights['base'], frozen_sha256=weights['frozen_sha256'],
                 training=dict(**pool, url=f"{base}/resolve/master/{pool['path']}/pool.json"),
                 expert=expert, evaluation=datafiles, results=primary)
    if not verify:
        emit(target/'hub180_manifest.json', index)
        return
    assert index == read(target/'hub180_manifest.json')
    delivered = read(evidence / 'archived180.json')
    model_done = read(evidence / 'model-verified180.json')
    assert model_done == dict(weights, verified=len(expert))
    assert delivered['repo']==pool['repo'] and delivered['version']==path
    local = evidence / 'tail180.json'
    if local.exists():
        for name, record in read(local).items():
            assert delivered['files'].setdefault(name,record) == record
    assert set(delivered['files']) == set(datafiles)
    for name, record in delivered['files'].items():
        assert record['anonymous'] is True
        assert all(record[k]==datafiles[name][k] for k in ['bytes','sha256'])
    emit(target/'hub180_verified.json', dict(
        tag=TAG, anonymous_sha256_match=dict(
            model_files=len(expert), evaluation_files=len(datafiles),
            total_bytes=sum(r['bytes'] for r in list(expert.values()) + list(datafiles.values()))),
        receipt=delivered['files'], model=weights['files'], training=pool))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--target', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--verify', action='store_true')
    args=parser.parse_args()
    main(args.evidence,args.target,args.verify)
