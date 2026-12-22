"""Build the local 65-pair review or a portable 19-rescue edition. Uses film147.py outputs."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,zipfile
here=Path(__file__).resolve().parent
details={
'48-572':'放置的最后一下。第 200 步看到的画面生成了后面 50 步，执行到 241 步时订书机已经对准。旧计划第 242 步只开 8.5%，重新观察后给全开目标，实际生成 85.1%。单独替换这一次开度也能救回。新画面用 8 份相同噪声分别重试。只重看也能 8 次成功，其中 5 次当步成功。加目标后 8 次都当步成功。',
'48-1323':'从第 201 步起改了整个搬运过程。重点对照第 225 步，物品在反应式路线下更靠近柜心。三份权重都在这一初景获救。',
'48-1490':'第一次重抓没有按要求张爪。最终成功包含其后多段自主调整，不能把整局收益都归到第一条指令。',
'48-1895':'第 100 步后给重抓目标，后续还发过放置目标。第 373 步才明显抬起。看第一次给点和最终成功之间的间隔。',
'48-1681':'自主会在第 459 步恢复。反应式第 112 步只开约 3%，随后反复退回重抓。只把三个目标强制填回也救不回这一段。同一现场由固定函数完整执行，到 377 步成功。先验证新动作是否张爪、是否真的拿起。',
'48-1692':'原动作能成功，函数担心放得太高而改道。只把第 241 步卸力姿态换成目标值，第 298 步能成，但需要腕部等关节突变。更直接的改法是先比较原方案与新方案，保留已能成功的原方案。',
'48-871':'第 144 至 145 步物品突然飞远。函数第 150 步才报警，已找不到可执行路线。物理对照中第 141 步撤回重抓能成，到第 150 步就晚了。先改触发时机。',
'48-1242':'物品没抬起，但离手仍近，直到第 400 步才重抓。第 412 步模型只开 4.55%。在第 100 步改由固定函数重抓，第 377 步成功。需要同时处理漏检和恢复动作。',
'48-1519':'第 220 步手机离手约 2.4 厘米，到第 225 步已超过 60 厘米。仅替换第 210 步的过沿姿态，物理回放第 252 步成功。第 233 步才改开度已经太晚。',
'48-1891':'物品没脱手，但移动受阻。第 225 步离柜心仍有 13.8 厘米。只改第 232 步下降姿态，回放第 249 步成功。先检查搬运和下放是否可行。'
}
def make(dest,folder):
    files=dest/'films'
    rows=[json.loads(p.read_bytes())for p in sorted(files.glob('*.json'))]
    assert len(rows)==65 and len({r['id']for r in rows})==65
    assert Counter(r['label']for r in rows)==dict(save=19,same=25,loss=5,failed=12,miss=4)
    for r in rows:
        f=files/(r['id']+'.mp4')
        assert r['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
        assert len(r['frames']) and r['focus']in r['frames']
    order=list(details)
    rows.sort(key=lambda r:(order.index(r['id'])if r['id']in order else 20, -r['weight'],r['seed']))
    def build(part):
        text=(here/'viewer147.html').read_text(encoding='utf8')
        embed=lambda d:json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
        return text.replace('__DATA__',embed(part)).replace('__DETAILS__',embed({r['id']:details[r['id']] for r in part if r['id']in details})).encode()
    (dest/'index.html').write_bytes(build(rows))
    wins=[r for r in rows if r['label']=='save']
    assert len(set(r['seed']for r in wins))==15
    if not folder:return
    zipname=folder/'GAR-19-rescues.zip'
    with zipfile.ZipFile(zipname,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        z.writestr('index.html',build(wins))
        hashes=[]
        for r in wins:
            for ext in ('.mp4','.json'):
                f=files/(r['id']+ext)
                z.write(f,'films/'+f.name)
                hashes.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  films/'+f.name)
        z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
        z.writestr('README.md',(here/'rescues147.md').read_bytes())
    with zipfile.ZipFile(zipname)as z:
        assert len(z.namelist())==41 and z.testzip()is None
    print(zipname,zipname.stat().st_size,hashlib.sha256(zipname.read_bytes()).hexdigest())

if __name__=='__main__':
    make(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
