"""Complete the missing prefix and suffix images of the 8 + 12 earlier takeover examples."""
from switch155 import M,G,B,read,write
from plan158 import D,digest
from pathlib import Path
import numpy as np,os,time,hashlib,sys,json,subprocess,resource,shutil
from concurrent.futures import ThreadPoolExecutor
def commands(r):
    with np.load(M/r['path'],allow_pickle=False)as z:
        if r.get('legacy'):return z['commands']
        return np.vstack((z['past'],z['tape']))
def plan():
    old=read(D/'manifest.json')
    rows=old[:]
    for r in rows:
        if r['style']=='recovery':
            r.update(control=hashlib.sha256(commands(r).tobytes()).hexdigest())
            with np.load(M/'frames152'/(r['key']+'.npz'))as a:np.save(D/'state'/(r['key']+'.npy'),a['q'])
    for x in read(M/'bank148.json')['rows']:
        key=x['key'];seed=x['seed'];n=x['n']
        with np.load(M/'bank148'/(key+'.npz'))as z:
            text=str(z['task']);state=z['state'];act=z['actions']
        with np.load(M/'tapes'/(key+'.npz'))as z:
            q=z['sensors'][:,-14:].astype('f')
            trace=json.loads(str(z['meta']))
            assert trace['job']['cut']==100 and trace['job']['route']=='regrasp'
            assert np.allclose(q[100],state,atol=1.e-5)and np.array_equal(q[101:151],act)
            assert q[112,6]>.98 and q.shape==(n+1,14)
        r=dict(key='retry-'+key,seed=seed,n=n,style='recovery',legacy=key,path=f'tapes/{key}.npz',
            tag='regrasp',text=text,cut=100,stop=192,targets=[[112,6],[124,0],[156,0],[172,6],[140,0],[192,0]],
            starts=list(range(101,192)))
        r['control']=hashlib.sha256(commands(r).tobytes()).hexdigest()
        np.save(D/'state'/(r['key']+'.npy'),q)
        rows.append(r)
    assert len(rows)==390 and len(set(r['key']for r in rows))==390
    selected=[r for r in rows if r['style']=='recovery']
    for r in selected:
        assert commands(r).shape==(r['n'],14)
        assert np.load(D/'state'/(r['key']+'.npy')).shape==(r['n']+1,14)
    write(D/'manifest159.json',rows)
    print('recovery',len(selected),sum(r['n']for r in selected),sum(len(r['starts'])for r in selected),flush=True)
def compile_capture():
    # Reuse the same camera, before-action sampling, controller and physics checks.
    source=(M/'dense158.py').read_text()
    source=source[:source.index('def render_all():')]
    source=source.replace('def scene(rows):','from recovery159 import commands\ndef scene(rows):')
    a=source.index("        wording=")
    z=source.index("        start=time.time()",a)
    source=source[:a]+"""        assert r['style']=='recovery'
"""+source[z:]
    s=source.index("        if r['style']=='follow':")
    e=source.index('        rgb.flush()',s)
    source=source[:s]+"""        if r.get('legacy'):
            with np.load(M/'bank148'/(r['legacy']+'.npz'))as a:
                same=bool(np.array_equal(a['rgb'],rgb[100]))
        else:
            with np.load(M/'frames152'/(r['key']+'.npz'))as a:
                same=bool(np.array_equal(a['rgb'],rgb[r['cut']:]))
        print('legacy view',r['key'],same,flush=True)
"""+source[e:]
    # Original takeover sensors were logged in float64. Bound the quantization on re-read.
    source=source.replace("assert np.array_equal(q,np.load(D/'state'/(r['key']+'.npy')))","assert np.allclose(q,np.load(D/'state'/(r['key']+'.npy')),rtol=0,atol=1e-5)")
    compile(source,'capture159.py','exec')
    write(M/'capture159.py',source)
def record():
    from handoff158 import idle
    idle()
    import capture159
    rows=[r for r in read(D/'manifest159.json')if r['style']=='recovery']
    def run(i):
        r=rows[i]
        if not (D/r['key']/'pass.json').is_file():capture159.launch(5+i%2,[r])
    with ThreadPoolExecutor(20)as pool:list(pool.map(run,range(20)))
    res=[read(D/r['key']/'pass.json')for r in rows]
    assert len(res)==20 and all(x['success'] and x['settled']for x in res)
    write(M/'receipts159.json',dict(count=len(rows),stabilized=20,frames=sum(r['n']for r in rows),same_views=sum(r['old_pixels']for r in res)))
if __name__=='__main__':
    if sys.argv[1]=='record':record()
    else:plan();compile_capture()
