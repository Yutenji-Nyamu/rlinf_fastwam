"""Repeat original once if the first forward differed even before optimizations were entered."""
from pathlib import Path
import json,sys,traceback
M=Path(__file__).resolve().parent
W=M.parent/'handoff152'
def compare():
    from style_job152 import measurement,read,save,J
    if (M/'reference152.json').is_file() or J.exists():return
    rows=read(M/'measure152.json')
    r0=rows[0]
    assert r0['option']=='original' and r0['warm']==[11,11]
    contenders=[r for r in rows[1:] if 'losses' in r]
    if not any(r['losses'][0][0]!=r0['losses'][0][0] for r in contenders):return
    # Every worker's first step uses the native stack. Test the unchanged path
    # again, now with the very same cached camera rows as the candidates.
    try:
        ref=measurement('original')
        compare_keys=('hashes','losses')
        verified={r['option']:all(r[k]==ref[k]for k in compare_keys) for r in contenders}
        choices=[r for r in contenders if verified[r['option']] and r['median']<.985*min(ref['median'],r0['median'])]
        option=min(choices,key=lambda x:x['median'])['option'] if choices else 'original'
        save(M/'reference152.json',dict(reference=ref,verified=verified,selected=option))
        save(M/'speed152.json',option)
        print('same camera-cache comparison',verified,'selected',option,flush=True)
    except Exception:
        save(M/'speed152.json','original')
        traceback.print_exc()
if __name__=='__main__':
    assert sys.argv[1]=='paired' and (W/'profiled.json').exists() and not (W/'smoke.json').exists()
    compare()
