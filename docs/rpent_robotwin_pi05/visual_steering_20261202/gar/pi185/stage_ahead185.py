"""Stage a verified 185 deck patch. Only arm it before the selected owner handoff."""
from pathlib import Path
import json
import hashlib
import os
import shutil
from paired185 import digest, change, read, save, subdeck

def stage(d, out):
    spec = read(d/'production.json')
    assert not out.exists() and spec['batch']==64 and spec['interim_eval']==[]
    out.mkdir()
    for file,sha in spec['code'].items():
        assert digest(d/file)==sha
        shutil.copyfile(d/file,out/file)
    for file in ['mix143.json','pool140d_labels.json','label114.json','active159.json']:
        shutil.copyfile(d/file,out/file)
    for file in ['ahead185.py','paired185.py']:
        shutil.copyfile(Path(__file__).with_name(file),out/file)
    file = out/'style_cache152.py'
    src = change(file.read_text(),'        views=stage.view(torch.uint16).numpy()',
        """        if hasattr(self,'ahead') and self.ahead.consume(keys,stage):
            return True,{}
        views=stage.view(torch.uint16).numpy()""")
    src = change(src,'        worker._prefix125=prefix',
        """        worker._prefix125=prefix
        from ahead185 import attach
        attach(worker,prefix,_slots,Path(__file__).resolve().parent)""")
    file.write_text(src)
    file=out/'train142.py'
    src=change(file.read_text(),'    main(sys.argv[1])',
        """    if sys.argv[1]=='fill' and not (HERE.parent/'handoff182/pi185/ahead-start.json').exists():
        subprocess.run([sys.executable,'-Bu',HERE/'paired185.py'],check=True,env=ENV)
    main(sys.argv[1])""")
    file.write_text(src)
    for f in out.glob('*.py'):
        compile(f.read_text(),f.name,'exec')
        spec['code'][f.name]=digest(f)
    save(out/'production.json',spec)
    subdeck(out,out.with_name(out.name+'-verify'),d.parent/'handoff182/joint185')

def install(d, out, backup):
    assert d.name=='main185-joint-64-12' and d.resolve()==d and out.resolve()==out
    old,new = [read(folder/'production.json') for folder in (d,out)]
    assert {k:v for k,v in old.items() if k!='code'}=={k:v for k,v in new.items() if k!='code'}
    for f,sha in old['code'].items():
        assert digest(d/f)==sha
    for f,sha in new['code'].items():
        assert digest(out/f)==sha
    files=['ahead185.py','paired185.py','style_cache152.py','train142.py']
    assert {f for f,v in new['code'].items() if old['code'].get(f)!=v}==set(files)
    assert not (d/'adopt185.json').exists() and not (d/'candidate185.json').exists()
    backup.mkdir()
    for name in files+['production.json']:
        if (d/name).exists():
            shutil.copyfile(d/name,backup/name)
        tmp=d/(name+'.ahead-tmp')
        shutil.copyfile(out/name,tmp)
        assert digest(tmp)==digest(out/name)
    for name in files+['production.json']:
        (d/(name+'.ahead-tmp')).replace(d/name)
    for name,v in read(d/'production.json')['code'].items():
        assert digest(d/name)==v
