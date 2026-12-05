import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
rows=[]
for line in (B/'results/contact-generalization-1205.log').read_text().splitlines():
 try:rows.append(json.loads(line))
 except ValueError:pass
o=D/'natural-success-examples-1205'
print(json.dumps(dict(time=time.time(),contact_done=len(rows),contact_last=rows[-3:],gallery=(B/'results/evening-gallery-1205.json').read_text() if (B/'results/evening-gallery-1205.json').exists() else None,gallery_log=(B/'results/evening-gallery-1205.log').read_text()[-1000:],natural_success=dict(manifest=(o/'source_manifest.json').exists(),labels=len(list((o/'annotations').glob('*/episode_*.json'))),log=(o/'prepare.log').read_text()[-3000:],prepared=json.loads((o/'PREPARED.json').read_text()) if (o/'PREPARED.json').exists() else None))))
