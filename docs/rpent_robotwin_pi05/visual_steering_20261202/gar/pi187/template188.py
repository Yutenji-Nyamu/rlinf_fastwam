"""Export the existing RPent adapter to the private server work directory (no login data)."""
from pathlib import Path
import sys,json,inspect
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import rpent186_drawer as d
bundle=dict(worker=d.WORKER,boot=d.BOOT,options=d.OPTIONS,names=d.NAMES,validate=inspect.getsource(d.check_call),exe=d.EXE)
f=Path(sys.argv[2])/'rpent-template188.json'
f.write_text(json.dumps(bundle),encoding='utf8')
