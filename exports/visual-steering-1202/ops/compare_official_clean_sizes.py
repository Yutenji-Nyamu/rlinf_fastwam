"""Compare the released ALOHA-AgileX clean-50 files and the distinct demo_clean files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import urlopen

HF = 'https://huggingface.co/api/datasets/TianxingChen/RoboTwin2.0/revision/'
REVISION = '9dc9299c163db059931898a9f0852098a61155a1'
MS = 'https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering/resolve/master/index.json'


def read(url):
    with urlopen(url, timeout=45) as response:
        return json.load(response)


def snapshot(info, filename):
    tasks = {}
    for row in info['siblings']:
        parts = row['rfilename'].split('/')
        if len(parts) == 3 and parts[0] == 'dataset' and parts[2] == filename:
            tasks[parts[1]] = {'bytes': row['size'], 'sha256': row['lfs']['sha256']}
    assert len(tasks) == 50
    return info['sha'], tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('publication_receipt', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        pinned, current, released = pool.map(read, (HF + REVISION + '?blobs=true', HF + 'main?blobs=true', MS))
    source_name = 'aloha-agilex_clean_50.zip'
    pinned_rev, original = snapshot(pinned, source_name)
    main_rev, latest = snapshot(current, source_name)
    _, demo = snapshot(current, 'demo_clean.zip')
    files = released['files']
    assert original.keys() == latest.keys() == demo.keys()
    assert {Path(k).stem: n for k, n in files.items() if k.startswith('expert/cameras/')} == {t: row['bytes'] for t, row in original.items()}
    total = json.loads(args.publication_receipt.read_bytes())['bytes']
    old_bytes = sum(row['bytes'] for row in original.values())
    main_bytes = sum(row['bytes'] for row in latest.values())
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), tasks=50,
                  pinned_revision=pinned_rev, hf_main_revision=main_rev, hf_pinned_bytes=old_bytes,
                  hf_main_bytes=main_bytes, archive_hashes_equal=sum(original[t]['sha256'] == latest[t]['sha256'] for t in original),
                  modelscope_complete_bytes=total, added_to_pinned_bytes=total-old_bytes,
                  added_to_pinned_percent=100*(total-old_bytes)/old_bytes, difference_from_main_bytes=total-main_bytes,
                  compressed_annotation_bytes=files['expert/robotwin50-expert-visual-v0.1.1.zip'],
                  comparison_path='dataset/<task>/' + source_name,
                  hf_main_demo_clean_bytes=sum(row['bytes'] for row in demo.values()),
                  demo_clean_comparison_path='dataset/<task>/demo_clean.zip',
                  hashes_equal_between_main_clean_variants=sum(latest[t]['sha256'] == demo[t]['sha256'] for t in latest))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
