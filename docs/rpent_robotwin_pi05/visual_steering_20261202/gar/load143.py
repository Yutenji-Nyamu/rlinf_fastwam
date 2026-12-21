"""Verify a downloaded GAR 108 training archive and localize its six LeRobot roots."""
import argparse
import hashlib
import json
from pathlib import Path


def restore(folder, output):
    root = Path(folder).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("Choose a new JSON file outside the downloaded archive")
    digests = (root / 'SHA256SUMS').read_text(encoding='utf8').splitlines()
    seen = set()
    for line in digests:
        checksum, name = line.split('  ', 1)
        path = root / name
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError(name)
        seen.add(name)
        h = hashlib.sha256()
        with path.open('rb') as file:
            for block in iter(lambda: file.read(8388608), b''):
                h.update(block)
        if h.hexdigest() != checksum:
            raise ValueError(f'{name}: wrong version, incomplete download or Git LFS pointer')
    if 'mix143.json' not in seen or sum(n.endswith('.parquet') for n in seen) != 108:
        raise ValueError("Missing GAR 108 inputs")
    manifest = json.loads((root / 'mix143.json').read_bytes())
    rows = manifest['all']
    starts = 0
    for row in rows:
        episode = f"{row['pool']}/data/chunk-000/episode_{row['episode']:06d}.parquet"
        if row['root'] != row['pool'] or episode not in seen:
            raise ValueError(episode)
        starts += sum(b - a for a, b in row['spans'])
        row['root'] = str(root / row['pool'])
    if len(rows) != 108 or starts != 20068:
        raise ValueError((len(rows), starts))
    with output.open('x', encoding='utf8') as file:
        json.dump(manifest, file, sort_keys=True, ensure_ascii=False)
    print(f'{len(rows)} episodes, {starts} supervised starts, {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    restore(args.folder, args.output)
