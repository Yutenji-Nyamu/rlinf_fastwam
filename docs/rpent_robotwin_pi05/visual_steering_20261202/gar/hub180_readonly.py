"""Check the published ModelScope data tail using two independent, anonymous readers."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def anonymous(item):
    key, obj = item
    url = obj['url']
    assert url.startswith('https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/')
    assert url.rsplit('/',1)[1] == key and key[-4:] in ('.zip','json','E.md')
    for attempt in range(3):
        try:
            start = time.monotonic()
            sha = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(url, timeout=35) as response:
                assert response.status == 200
                for chunk in iter(lambda:response.read(4<<20), b''):
                    sha.update(chunk)
                    size += len(chunk)
            assert size == obj['bytes'] and sha.hexdigest() == obj['sha256']
            print(key, size, round(time.monotonic()-start,1), flush=True)
            return key, dict(bytes=size,sha256=sha.hexdigest(),anonymous=True)
        except Exception as err:
            if attempt==2:
                raise RuntimeError(type(err).__name__+' '+key) from None
            time.sleep(2+attempt)


if __name__=='__main__':
    manifest=json.loads((Path(__file__).resolve().parent/'hub180_manifest.json').read_bytes())
    rows=manifest['evaluation']
    todo=[(name,r) for name,r in reversed(list(rows.items())) if name.startswith('gar174-100000-') or name in ('README.md','groups.json','gar174-follow-cfg.zip')]
    output=Path(sys.argv[1])/'tail180.json'
    result={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(anonymous,item)for item in todo]
        for job in as_completed(jobs):
            key,record=job.result()
            result[key]=record
            output.write_text(json.dumps(result,indent=2),encoding='utf8')
