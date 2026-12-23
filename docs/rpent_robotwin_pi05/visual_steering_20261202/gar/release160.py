"""Publish a standalone action-only view of the same episodes. The full RGB release is separately accounted for."""
from pathlib import Path
import sys,os,re,io,hashlib,json,time,zipfile
import numpy as np
from switch155 import M,G,read,write
from plan158 import D,commands
from recovery159 import commands as recovery
from pack159 import groups
H=G/'handoff160'
def material():
    rows=read(D/'manifest159.json')
    assert sum(map(len,groups().values()))==len(rows)==390
    out=H/'GAR159-actions.zip'
    if not out.exists():
        temp=out.with_suffix('.partial')
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
            for r in rows:
                a=recovery(r)if r['style']=='recovery'else commands(r)
                q=np.load(D/'state'/(r['key']+'.npy'),allow_pickle=False)
                assert hashlib.sha256(a.tobytes()).hexdigest()==r['control']
                assert a.shape==(r['n'],14) and q.shape==(r['n']+1,14)
                assert np.isfinite(a).all() and np.isfinite(q).all()
                buf=io.BytesIO();np.savez(buf,commands=a,q=q)
                z.writestr('episodes/'+r['key']+'.npz',buf.getvalue())
            z.write(D/'manifest159.json','manifest159.json')
            z.writestr('README.md',"""# GAR 159 动作与轨迹索引
本包提供本次增量的全部 390 条控制轨迹，共 105,852 个动作。每条轨迹有一个 episodes/名称.npz。commands 是实际下发的 14 维控制，q 是动作前及终态的关节与夹爪目标，比动作多一行。训练取第 t 帧后从 q[t+1] 读取动作，按 starts 与 stop 裁出有效范围。
三种风格各 34 条。follow 有 93 组 268 条路线。恢复 20 条。基座沿用本仓库 gar/149。索引给出当前取样方案。动作包适合查看轨迹和重做窗口，三相机训练还需配套分卷。完整分卷索引为同目录的 volumes.json。
""")
        temp.replace(out)
    with zipfile.ZipFile(out)as z:
        assert z.testzip() is None and len(z.namelist())==392
        assert z.read('manifest159.json')==(D/'manifest159.json').read_bytes()
        for r in rows:
            with np.load(io.BytesIO(z.read('episodes/'+r['key']+'.npz')),allow_pickle=False)as q:
                assert hashlib.sha256(q['commands'].tobytes()).hexdigest()==r['control']
                assert np.array_equal(q['q'],np.load(D/'state'/(r['key']+'.npy'),allow_pickle=False))
    print('verified 390 episodes',out.stat().st_size,flush=True)
    return out
if __name__=='__main__':
    out=material()
    if sys.argv[1]=='start':
        p=M
        text=(M/'pub159.py').read_text()
        payload={'starts':116079}
        src=text[text.index('source=(p/'):text.index('for volume_key,')].replace('public159.json','motion160.json')
        exec(compile(src,'publish-existing-actions','exec'))
        assert repo=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
        for file in (out,D/'manifest159.json',M/'restore159.py'):
            store_file(file.name,file)
        assert len(receipt['files'])==3 and all(v['anonymous']for v in receipt['files'].values())
        print('motion online',flush=True)
