"""Blind repeat review of initial unexecuted drafts. Do not give the evaluator later observations."""
import prompt188 as api
from pathlib import Path
import json,gzip,sys,concurrent.futures,hashlib
HINTS=[
    '右手是否抓住把手并拉开。左手已夹持时，重点检查越沿净空和张开时的落点。只有明确落在外面或碰沿才补越沿点和释放点。',
    '左手贴近桌面后是否先横推积木再合爪？对照夹轴与积木中心，必要时在闭合前给一个接近点和一个闭合点，给接收手留出空间。',
    '抓罐手在闭爪瞬间能否夹住罐身，松手时是否已经进篮？若两者都合理，不要仅因中段高度不理想就改抓取。只有抓空或落在篮外才改该处，别同时改两处。',
    '分别找两罐和盒沿，逐一确认两手闭合点对准的是自己的罐而非盒边。先修最早抓偏的一手，保留另一手。',
    '分别看扫码器握柄和物品是否对准夹指中心。夹持已可靠才看扫描方向与条码面。不要把像素级差异当成漏抓。']
def hint(t):
    return ('最早的关键接触优先。'+HINTS[t]+' 叠图标的是两指中点。图像遮挡、关节目标瞬时跳变都不足以断定物体会掉。'
        '若改，写出第几步、哪只手和可观察的错误，只给解决该错误需要的少数目标。')
def pick(rows):
    for r in rows:
        if r['a']==r['p'] and (r['a'] or not r['f']):continue
        # First draft for each. Additional checks at fixed release and second-grasp phases.
        yield [r['t'],r['seed'],0]
        if r['t'] in (0,3):
            nxt=next((j for j,h in enumerate(r['hist']) if h['start']==160),None)
            if nxt is not None:yield [r['t'],r['seed'],nxt]
if __name__=='__main__':
    api.work=Path(sys.argv[1]).resolve()
    api.refs=json.loads((api.work/'audit188-hash-keys-50.json').read_bytes())
    api.out=api.work/'contacts188'
    api.out.mkdir(exist_ok=True)
    api.dry=sys.argv[2:]!=['review']
    cases=list(pick(json.loads(gzip.decompress((api.work/'audit188-cases50.json.gz').read_bytes()))))
    assert len({(t,s) for t,s,_ in cases})==31 and len(cases)==len({tuple(v)for v in cases})
    panel=[]
    for t in range(5):
        api.ADDITION=hint(t)
        with concurrent.futures.ThreadPoolExecutor(4)as pool:
            for r in pool.map(api.one,[v for v in cases if v[0]==t]):
                panel.append(r)
                print(r['case'],r['old'],r.get('now'),flush=True)
    if not api.dry:(api.out/'reviewed.json').write_text(json.dumps(panel,ensure_ascii=False),encoding='utf8')
