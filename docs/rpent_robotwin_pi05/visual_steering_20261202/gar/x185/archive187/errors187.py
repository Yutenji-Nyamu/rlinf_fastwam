"""Replay only the already emitted Astra tool calls. Never modifies running trials."""
from pathlib import Path
import sys,json,os,collections,hashlib
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]/'handoff182/astra187'
sys.path.insert(0,str(root))
from free187 import convert
read=lambda x:json.loads(x.read_bytes())
def probe():
    locations={}
    for tr in sorted((root/'v2/live').glob('*-pi/trace.json')):
        hist=read(tr)
        if len(hist)<2:continue
        bad=[]
        for j,cur in enumerate(hist[:-1]):
            result=read(tr.parent/f'frame-{j+1:03d}.json')
            if not result['issue'] or hist[j+1]['start']!=cur['start'] or cur['answer']['decision']!='edit':continue
            draft=np.load(tr.parent/f'frame-{j:03d}.npy')
            edits=cur['answer']['edits']
            try:convert('pi',draft,edits)
            except ValueError as exc:reason=str(exc)
            else:raise AssertionError('mismatch')
            assert reason in result['issue'],(j,reason,result['issue'])
            slots=collections.defaultdict(list)
            for e in edits:slots[(e['slot'],e['arm'])].append(e)
            keep=[];invalid=[]
            for key,targets in slots.items():
                try:convert('pi',draft,targets)
                except ValueError:invalid.append(key[0])
                else:keep.extend(targets)
            if keep:convert('pi',draft,keep)
            bad.append(dict(at=j+1,fields=len(edits),kept=len(keep),slots=len(slots),unreachable=invalid,
                repeat=bool(np.array_equal(draft,np.load(tr.parent/f'frame-{j+1:03d}.npy')))))
        if bad:
            locations[tr.parent.name]=dict(total=len(hist),accepted=sum(a['answer']['decision']=='accept'for a in hist),
                rejected=len(bad),salvageable=sum(e['kept']>0 for e in bad),repeated=sum(e['repeat']for e in bad),fails=bad)
    return locations
if __name__=='__main__':
    info=probe()
    p=here/'errors187.json';p.with_suffix('.tmp').write_text(json.dumps(info));p.with_suffix('.tmp').replace(p)
    print([(k,v['total'],v['rejected'],v['salvageable'],v['repeated']) for k,v in info.items()])
