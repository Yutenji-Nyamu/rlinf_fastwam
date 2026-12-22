"""Verify the two deliverables for each pair with a complete H.264 decode.
Pass SITE, previous films metadata, original projection archive, ffmpeg, local output directory.
Optional 'first4' prepares a small standalone subset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,sys,zipfile,re,subprocess,os
here=Path(__file__).resolve().parent
site,previous,projection,ff,out=map(Path,sys.argv[1:6])
small='first4'in sys.argv[6:]
pairs=json.loads((here/'pairs148.json').read_bytes())
assert len(pairs)==len({p['id'] for p in pairs})==25
if small:pairs=pairs[:4]
assert sum(x['label']=='save'and x['weight']==48 for x in pairs)==4
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def inspect(a):
    key=a['id']
    flags={}
    for flavor,size in [('clean','640x240'),('marked','1280x480')]:
        f=site/(flavor+'-'+key+'.mp4')
        doc=json.loads(f.with_suffix('.json').read_bytes())
        assert doc['sha256']==digest(f) and doc['bytes']==f.stat().st_size
        assert doc['frames']==701 and doc['id']==key
        stream=subprocess.run([str(ff),'-nostdin','-hide_banner','-xerror','-threads','2','-i',str(f),
            '-map','0:v','-progress','pipe:1','-f','null','-'],capture_output=True,check=True)
        line=next(x for x in stream.stderr.decode('utf8',errors='replace').splitlines()if 'Video: h264'in x)
        assert size in line and '25 fps' in line and 'yuv420p'in line,line
        assert re.findall(rb'^frame=(\d+)',stream.stdout,flags=re.M)[-1]==b'701'
        flags[flavor]=doc
    clean=flags['clean'];mark=flags['marked']
    sides=clean['sides']
    assert mark['edge_v1'] and mark['numbered'] and mark['badge_front'] and mark['exclusive']
    assert [x['success']for x in sides]==a['outcomes'] and [x['n']for x in sides]==a['n']
    assert all(x['compared']==28*x['n']and x['frames']==x['n']+1 for x in sides)
    diffs=[d for x in sides for d in x['rgb_diff'].values()]
    assert len(diffs)==mark['checked']
    assert max(x['maximum']for x in sides)<1e-5
    return dict(id=key,steps=sum(a['n']),observations=len(diffs),maximum=max(x['maximum']for x in sides),
        mismatches=sum(d[2]>0 for d in diffs),rgb_max=max(d[0]for d in diffs),repeats=mark['repeats'],
        mp4_max_mae=round(mark['max_mae'],4),clean=clean['sha256'],marked=mark['sha256'])
with ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(inspect,pairs))
report=dict(pairs=len(rows),per_video=701,fps=25,steps=sum(r['steps']for r in rows),
    observations=sum(r['observations']for r in rows),mismatches=sum(r['mismatches']for r in rows),
    maximum=max(r['maximum']for r in rows),repeats=sum(sum(r['repeats'])for r in rows),
    max_mae=max(r['mp4_max_mae']for r in rows))
print(report,flush=True)
assert not report['mismatches']
tag='GAR-48k-4-numbered' if small else 'GAR-25-steps'
bundle=out/(tag+'.zip')
s=(here/'viewer148.html').read_text(encoding='utf8').replace('__DATA__',json.dumps(pairs,ensure_ascii=False))
if small:
    s=re.sub(r'<button data-tab="ten".*?</button><button data-tab="saved".*?</button>','',s)
    s=s.replace('两组共 25 对，其中 4 对重叠','48k 的 4 次引导救回')
else:assert s==(site/'index.html').read_text(encoding='utf8')
with zipfile.ZipFile(projection)as src,zipfile.ZipFile(bundle,'w',allowZip64=True)as z:
    def put(name,data):
        info=zipfile.ZipInfo(name,(2026,12,22,0,0,0))
        info.compress_type=zipfile.ZIP_STORED if name.endswith('.mp4')else zipfile.ZIP_DEFLATED
        z.writestr(info,data)
    put('index.html',s)
    put('README.md','''# GAR 主相机逐动作对照
解压后打开 index.html。左侧自主，右侧反应式。同一权重和初景。关键段默认半速，原速度每秒 25 个动作。第 0 帧为初景。先结束的一侧保持末帧。
marked 为标记版，clean 为纯画面。蓝绿线为两侧左手在过去 46 步的实测轨迹，橙色是物体。右侧粉色菱形是姿态目标的位置，括号是开爪要求。括号并不表示模型已张爪。边缘三角只指示画外方向。
这些是按原始控制量用原生物理逐步复拍的画面。索引记录初景、原结果、动作数、复拍状态误差、原始相机核验及两个视频的 SHA-256。raw 下的 JSON 记录同期执行的引导、实测投影和核验信息。投影采用原始单侧 320×240 坐标。终局后不追加动作。
''')
    put('index.json',json.dumps(dict(summary=report,checks=rows,items=pairs),indent=1,ensure_ascii=False))
    for a in pairs:
        key=a['id']
        for flavor in ['marked','clean']:
            f=site/(flavor+'-'+key+'.mp4')
            put(f.name,f.read_bytes())
            put('raw/'+f.stem+'.json',f.with_suffix('.json').read_bytes())
        ev=json.loads((previous/(key+'.json')).read_bytes())['events']
        raw=json.loads(src.read(key+'/pair.json'))
        raw.update(events=ev,outside=json.loads((here/'edge148.json').read_bytes())[key])
        put('raw/'+key+'.json',json.dumps(raw,separators=(',',':'),ensure_ascii=False))
with zipfile.ZipFile(bundle)as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))==3+len(pairs)*5
    for name in z.namelist():
        if not name.endswith('.mp4'):
            data=z.read(name)
            for prefix in ('root','home','data','data2'):
                assert ('/'+prefix+'/').encode() not in data,name
            assert not re.search(rb'(?i)(password|authorization|ssh-[a-z0-9]+|ghp_|github_pat_|BEGIN OPENSSH|[a-z]:\\\\|[\w.-]+@[\w.-]+)',data),name
            for forbidden in os.environ.get('GAR_PACKAGE_EXCLUDE','').split(','):
                if forbidden:assert forbidden.encode() not in data,name
report.update(file=bundle.name,sha256=digest(bundle),bytes=bundle.stat().st_size)
(out/(tag+'.json')).write_text(json.dumps(dict(summary=report,checks=rows),indent=1)+'\n',encoding='utf8')
print(report['file'],report['bytes'],report['sha256'])
