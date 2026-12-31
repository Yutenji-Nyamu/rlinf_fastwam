"""Build Linux equivalents from validated role definitions, excluding any connection info."""
import inspect,sys,json
from pathlib import Path
Q=Path(__file__).resolve().parent
import purepc188 as pc
dr=pc.dr
r=pc.relay
def bundle():
    direct=inspect.getsource(dr.planner).replace('shutil.which("codex.exe")','str(BIN)')
    direct=direct.replace('json.dumps([f["decision"]|{"result":f["receipt"]["data"]} for f in trace[-14:]],allow_nan=False)','planner_history(obs,trace)')
    assert 'planner_history(obs,trace)' in direct
    ask=inspect.getsource(r.ask).replace("shutil.which('codex.exe')","str(BIN)")
    # Only the current bounded protocol. The worker provides the selected version of decision().
    ask=ask[:ask.index('        from rpent187 import TASKS')]+ask[ask.index("        prompt='\\n'.join([x['context'],decision(x['budget'])"):]
    ask=ask[:ask.index("    elif bounded:")]+ask[ask.index("    (folder/'input.txt')"):]
    source="import base64,hashlib,io,json,sys,time,os,tempfile,shutil,subprocess\nfrom pathlib import Path\nfrom PIL import Image\n"
    source+=inspect.getsource(dr.check_call)
    source+=f"def schema():return {dr.schema()!r}\n"
    for name,val in dict(MODEL=r.MODEL,OPTIONS=dr.OPTIONS,NAMES=dr.NAMES,RULES=r.RULES,schema_review=r.schema,PLANNER=direct,ASK=ask).items():
        source+=name+'='+repr(val)+'\n'
    for code in (source,direct,ask):compile(code,'format','exec')
    return source
if __name__=='__main__':(Q/'formats189.py').write_bytes(bundle().encode())
