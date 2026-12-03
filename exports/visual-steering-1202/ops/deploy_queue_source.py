import json,tarfile,ast
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(b/'runtime-queue-source.tar') as archive:
    members=archive.getmembers()
    assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and m.isfile() for m in members)
    for m in members:
        if m.name.endswith('.py'):ast.parse(archive.extractfile(m).read(),filename=m.name)
    archive.extractall(b,filter='data')
print(json.dumps(dict(installed=[m.name for m in members],syntax_ok=True)))
