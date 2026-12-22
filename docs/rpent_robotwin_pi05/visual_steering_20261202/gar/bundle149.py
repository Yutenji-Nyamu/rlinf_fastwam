"""Build a standalone archive with the original inputs, generated plans and measured controls."""
from pathlib import Path
import json,zipfile,hashlib,sys,io,re
import numpy as np
from build149 import make
base=Path(__file__).resolve().parent
site,films,projection,ff,out,forecast,traces=map(Path,sys.argv[1:])
# Reuse the exact H264/frame/ground-truth checks in 148.
src=(base/'check_video148.py').read_text(encoding='utf8')
ctx=dict(__file__=str(base/'check_video148.py'),__name__='quality')
exec(compile(src[:src.index("tag='GAR-48k")],'check_video148.py','exec'),ctx)
report=ctx['report'];rows=ctx['rows']
assert not report['repeats'] and len(rows)==25
cases=make(site,forecast)
lines=json.loads(forecast.read_bytes())
bundle=out/'GAR-25-render.zip'
seen=set();meta={};plans=0;stopped=0;terminal=0;total=0
deny=re.compile(rb'(?i)(?:password=|authorization:|ssh-rsa|ghp_|github_pat_|BEGIN OPENSSH|[a-z]:\\\\|[\w.-]+@[\w.-]+|/(?:data2?|home|root)/)')
def put(name,data):
    assert name not in seen and not name.startswith('/') and '..' not in Path(name).parts
    if isinstance(data,str):data=data.encode()
    if name.endswith(('.md','.json','.jsonl','.html')):assert not deny.search(data),name
    seen.add(name)
    meta[name]=hashlib.sha256(data).hexdigest()
    info=zipfile.ZipInfo(name,(2026,12,22,0,0,0))
    info.compress_type=zipfile.ZIP_STORED if name.endswith(('.mp4','.npz'))else zipfile.ZIP_DEFLATED
    z.writestr(info,data)
def npz(f):return np.load(io.BytesIO(orig.read(f)),allow_pickle=False)
with zipfile.ZipFile(bundle,'w',allowZip64=True)as z,zipfile.ZipFile(traces)as orig,zipfile.ZipFile(projection)as xy:
    put('index.html',(site/'index.html').read_bytes())
    put('README.md',(base/'104_render149.md').read_bytes())
    put('forecast149.json',forecast.read_bytes())
    for f in orig.namelist():
        assert re.fullmatch('traces/[a-zA-Z0-9_./-]+',f) and f.endswith(('.npy','.npz','.json','.jsonl'))
        put(f,orig.read(f))
    for item in cases:
        key=item['id']
        for flavor in ['clean','marked']:
            name=flavor+'-'+key
            put(name+'.mp4',(site/(name+'.mp4')).read_bytes())
            put('raw/'+name+'.json',(site/(name+'.json')).read_bytes())
        raw=json.loads(xy.read(key+'/pair.json'))
        raw.update(events=json.loads((films/(key+'.json')).read_bytes())['events'],
                   outside=json.loads((base/'edge148.json').read_bytes())[key])
        put('raw/'+key+'.json',json.dumps(raw,ensure_ascii=False))
        for i,lane in enumerate(['autonomous','reactive']):
            prefix=f'traces/{key}/{lane}/'
            with npz(prefix+'executed142.npz')as d,npz(prefix+'planned149.npz')as a:
                v=lines[key][i];n=len(v);plans+=n
                assert a['action14'].shape==(n,50,14) and a['tcp_xyz'].shape==(n,50,2,3)
                assert np.array_equal(a['start'],item['starts'][i])
                assert np.array_equal(a['end'],raw['rgb'][i][1:])
                assert np.array_equal(a['head_xy'].round(3),np.array([x['xy'] for x in v]))
                P=a['projection'];xyz=a['tcp_xyz'].reshape(-1,3)
                pts=np.c_[xyz,np.ones(len(xyz))]@P.T
                np.testing.assert_allclose(pts[:,:2]/pts[:,2:],a['head_xy'].reshape(-1,2),atol=1e-6)
                for j,(u,b) in enumerate(zip(a['start'],a['end'])):
                    with npz(prefix+f'input-{u:04d}.npz')as inp:assert np.array_equal(a['action14'][j],inp['actions'])
                    assert np.array_equal(a['action14'][j][:b-u],d['issued14'][u:b])
                    total+=int(b-u)
                    if b-u<50:
                        if b==item['n'][i]:terminal+=1
                        else:stopped+=1
    report.update(decisions=plans,short_terminal=terminal,interruptions=stopped,trajectories=50)
    assert total==report['steps']==26558 and plans==545
    put('index.json',json.dumps(dict(summary=report,checks=rows,items=cases),indent=1,ensure_ascii=False))
    put('SHA256SUMS',''.join(f'{meta[k]}  {k}\n' for k in sorted(meta)))
with zipfile.ZipFile(bundle)as z:
    assert len(z.namelist())==len(seen) and z.testzip() is None
report.update(file=bundle.name,files=len(seen),sha256=ctx['digest'](bundle),bytes=bundle.stat().st_size)
(out/'GAR-25-render.json').write_text(json.dumps(dict(summary=report,checks=rows),indent=1)+'\n')
print(report,flush=True)
