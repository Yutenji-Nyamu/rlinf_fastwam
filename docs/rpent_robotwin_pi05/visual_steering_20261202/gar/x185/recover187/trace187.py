"""Substep contact inspection at each object jump over 10 mm."""
from cohort187 import *
import impulse187, time
if __name__=='__main__' and len(sys.argv)==1:
    while not (D/'impulse.json').exists():time.sleep(3)
    keys=[r['key'] for r in read(D/'impulse.json')['items'] if r['peak_mm']>10]
    if not keys:
        save(D/'trace.json',dict(items=[]))
        raise SystemExit()
    sys.argv.extend(keys)
file=M/'x186/recoverwide_trace.py'
body=file.read_text()
assert "('xrecover186-','repair185-')"in body
body=body.replace("('xrecover186-','repair185-')","('react187-',)").replace("from recoverwide import H,D,","from recoverwide import H,")
exec(compile(body,str(file),'exec'))
