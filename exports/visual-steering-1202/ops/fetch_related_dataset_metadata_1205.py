"""Fetch small primary-source metadata only, not videos, weights or full datasets."""
import concurrent.futures,json,urllib.request
from pathlib import Path
B=Path(__file__).resolve().parents[1];out=B/'references/datasets-1205';out.mkdir(parents=True,exist_ok=True)
urls={
 'vigar-files':'https://huggingface.co/api/models/DAGroup-PKU/ViGAR',
 'tacor-files':'https://huggingface.co/api/datasets/Myungkyu/RoboDojo-preset-luna',
 'actionsketcher-files':'https://huggingface.co/api/datasets/petersonco/actionsketcher_libero',
 'vigar-download':'https://raw.githubusercontent.com/DAGroup-PKU/ViGAR/main/docs/download.md',
 'hint-readme':'https://raw.githubusercontent.com/robot-hint/HINT/main/README.md',
 'tacor-readme':'https://huggingface.co/datasets/Myungkyu/RoboDojo-preset-luna/raw/main/README.md',
}
def fetch(item):
    name,url=item
    try:
        with urllib.request.urlopen(url,timeout=35) as r:data=r.read(8_000_001)
        assert len(data)<8_000_001
        (out/(name+'.txt')).write_bytes(data)
        try:
            x=json.loads(data);return dict(name=name,url=url,bytes=len(data),revision=x.get('sha'),
                files=[s['rfilename'] for s in x.get('siblings',[]) if any(k in s['rfilename'] for k in ['README','dataset.json','anno','meta/','reasoning','jsonl'])][:80])
        except ValueError:return dict(name=name,url=url,bytes=len(data),text=data.decode()[:9000])
    except Exception as e:return dict(name=name,url=url,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(fetch,urls.items()))
(out/'inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False))
