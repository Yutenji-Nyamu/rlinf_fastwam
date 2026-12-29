"""Offline helper. Review the previous target instead of chasing each new half-open crossing."""
from pathlib import Path
import json,io,zipfile
import numpy as np

PROMPT = """先判断物品落点是否在抽屉内且有余量，再核对松开和撤手。O 表示刚过半开。
第一次检查可给一个全开目标。改稿优先核对原时刻与稍后开度。
如果落点仍贴边，改落点或改变释放时刻。已满足开度时，不要只追着新的 O 调整。
相同修改会得到原稿。请选择已有可行稿，或指出新的具体风险并给不同目标。
执行须明确 ACCEPT。"""

def feedback(proposal,start,goals,seen):
    # 'seen' is local to one checkpoint/observation/noise and reset after execution.
    key=tuple(sorted((g['slot'],g['offset'],tuple(g['values'])) for g in goals))
    old=seen.get(key)
    if old is not None and not np.array_equal(old,proposal):
        raise ValueError('same key gave a new proposal; invalidate cached candidates')
    out=[]
    for slot,col,target in key:
        if col not in (6,13) or len(target)!=1:continue
        assert 1<=slot<=len(proposal)
        last=min(slot+6,len(proposal))
        out.append(dict(arm='left' if col==6 else 'right',slot=slot,absolute=start+slot,
                        requested=target[0],planned=round(float(proposal[slot-1,col]),5),
                        later_slot=last,later=round(float(proposal[last-1,col]),5)))
    seen[key]=proposal.copy()
    return dict(repeated=old is not None,opening=out)

def main():
    out={}
    with zipfile.ZipFile(Path(__file__).parent/'paired186/drawer-1997-1097.zip') as z:
        for name in ('1997/100000-check','1097/100000-check','1097/180000-check'):
            seen={}
            turns=json.loads(z.read(name+'/run.json'))['turns']
            rows=[]
            for t in turns[1:]:
                assert t['start']==160 and t['request']['noise_seed']==turns[1]['request']['noise_seed']
                with np.load(io.BytesIO(z.read(t['draft'])))as data:cmd=data['proposal']
                rows.append(feedback(cmd,t['start'],t['request']['gar']['goals'],seen))
            out[name]=rows
    assert sum(v['repeated'] for r in out.values() for v in r)==1
    assert out['1097/180000-check'][-1]['repeated']
    assert out['1997/100000-check'][-1]['opening'][0]['slot']==98
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
