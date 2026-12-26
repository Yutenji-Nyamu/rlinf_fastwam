"""Match GAR 174 to the existing 59 volumes and training manifest without re-publishing them."""
from pathlib import Path
import requests,hashlib,json,sys
from modelscope.hub.api import HubApi
repo='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221';ep='https://www.modelscope.cn';api=HubApi(endpoint=ep)
s=requests.Session();s.trust_env=False
f=s.get(ep+'/datasets/'+repo+'/resolve/master/gar/166/pool.json',timeout=45);f.raise_for_status();d=f.json()
rows={}
for i in range(1,12):
 page=api.get_dataset_files(repo_id=repo,page_number=i,page_size=100)
 rows.update({k['Path'].strip('/'): k for k in page if k['Type']not in ('dir','tree')})
 if len(page)<100:break
root=Path(__file__).resolve().parent
def sha(blob):return hashlib.sha256(blob).hexdigest()
assert sha(f.content)=='57260fb53f6f99e3b157bad8cc5a91f4cf6907175c9ac6436ae7358bc96b2749'
assert d['episodes']==498 and d['starts']==116079
assert len(d['files'])==60 and sum(key.endswith('.zip')for key in d['files'])==59
for key,expected in d['files'].items():
    entry=rows['gar/'+key]
    assert entry['Size']==expected['bytes'] and entry['Sha256']==expected['sha256'],key
r=s.get(ep+'/datasets/'+repo+'/resolve/master/gar/166/manifest159.json',timeout=45)
r.raise_for_status()
manifest=sha(r.content)
assert manifest==d['files']['166/manifest159.json']['sha256']
assert sha((root.parent/'dense158/manifest159.json').read_bytes())==manifest
recipe=json.loads((Path(sys.argv[1])/'recipe.json').read_bytes())
assert recipe['style_key']==manifest and recipe['horizon']==100 and recipe['name']=='gar174-one'
out=dict(repo=repo,path='gar/166',index_sha256=sha(f.content),manifest_sha256=manifest,files_checked_against_catalog=60,
         anonymous_downloads=['gar/166/pool.json','gar/166/manifest159.json'],volumes=59,bytes=sum(v['bytes']for k,v in d['files'].items() if k.endswith('.zip')),
         episodes=d['episodes'],starts=d['starts'],manifest_matches_recipe=True)
(root/'pool180.json').write_text(json.dumps(out,indent=2))
print(out)
