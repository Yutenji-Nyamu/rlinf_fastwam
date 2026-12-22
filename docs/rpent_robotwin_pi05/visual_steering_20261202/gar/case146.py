"""Read the 19 published experiment ZIPs locally. No GPU or simulator required.
python case146.py build <folder-with-19-zips> <output-folder>
python case146.py report <local-traces.zip> <output-folder>
The input order is autonomous, reactive, fixed k4. All displayed step numbers are one-based.
"""
import sys, json, math, collections, io, statistics
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

def read(z, name):
    return json.loads(z.read(name))

def lines(z, name):
    return [json.loads(s) for s in z.read(name).splitlines()]

def prepare(folder, path):
    cases = []
    with ZipFile(path, 'w') as out:
        for w in (48000, 50000, 45000):
            z = {f.stem.split('-', 1)[1]: ZipFile(f) for f in folder.glob(str(w)+'-*.zip')}
            scores = {k: read(v, 'group.json')['failed'] for k,v in z.items()}
            modes = [z[k] for k in ('guided-k0','reactive','guided-k4')]
            for name in sorted(k for k in modes[1].namelist() if k.endswith('/reaction.jsonl')):
                root = name[:-len('reaction.jsonl')]
                rx = lines(modes[1],name)
                guided = [x for x in rx if x['outcome'] in ('regenerated','reobserved')]
                init = read(modes[1],root+'initial.json')
                seed = init['seed']
                if not guided and seed not in scores['reactive']:
                    continue
                key = f'{w//1000}-{seed}'
                row = dict(id=key,w=w//1000,seed=seed,init=init['xyz'],rx=rx,goal=init['goal'],
                           scores={k:int(seed not in y) for k,y in scores.items()},modes=[])
                for i,src in enumerate(modes):
                    r = read(src,root+'review142.json')
                    chunks = lines(src,root+'chunks.jsonl')
                    row['modes'].append(dict(ok=r['native_success'],steps=r['steps'],pairs=r['frame_steps'],fps=r['fps'],
                        chunks=[{k:c[k] for k in ('start','end','gar','noise_seed')} for c in chunks]))
                    for f in ('review142.mp4','executed142.npz'):
                        out.writestr(key+'/'+str(i)+f[-4:],src.read(root+f))
                for x in guided:
                    t = x['start']
                    with np.load(io.BytesIO(modes[1].read(root+f'input-{t:04d}.npz')),allow_pickle=False) as data:
                        x['generated'] = data['actions'].tolist()
                    prop = f'proposal-{t:04d}.npy'
                    if root+prop in modes[1].namelist():
                        out.writestr(key+'/'+prop,modes[1].read(root+prop))
                cases.append(row)
            for archive in z.values():
                archive.close()
        out.writestr('cases.json',json.dumps(cases,separators=(',',':')),compress_type=ZIP_DEFLATED)

def series(data, init):
    obj,drawer,tcp = (data[k] for k in ('object_xyz','drawer_xyz','left_tcp_xyz'))
    delta = obj-drawer
    cols = [np.linalg.norm(delta[:,:2],axis=1)*1000,
            np.linalg.norm(obj[:,:2]-tcp[:,:2],axis=1)*1000,
            (obj[:,2]-init[0][2])*1000, (init[1][1]-drawer[:,1])*1000,
            100*data['issued14'][:,6],100*data['grip'][:,0],
            1000*delta[:,2], np.linalg.norm(obj[:,:2]-np.array(init)[0,:2],axis=1)*1000]
    return np.round(np.array(cols).T,2)

def describe(z, c):
    key = c['id']
    tr = []
    for i,m in enumerate(c['modes']):
        with np.load(io.BytesIO(z.read(key+f'/{i}.npz')),allow_pickle=False) as d:
            tr.append({k:d[k] for k in d.files})
        assert len(tr[-1]['step'])==m['steps']
        m['trace'] = series(tr[-1],c['init'])
        m['at'] = [v['start'] for v in m['chunks']]+[m['steps']]
    a,b,k4 = c['modes']
    n = min(a['steps'],b['steps'])
    diff = np.flatnonzero(np.any(tr[0]['issued14'][:n]!=tr[1]['issued14'][:n],axis=1))
    common = int(diff[0]) if len(diff) else n
    visits, events = [], []
    for row in c['rx']:
        d = row['decision']
        t = row['start']
        if d['route']=='review':
            visits.append([t,d['reason'],d.get('veto','unknown')])
        if row['outcome'] not in ('regenerated','reobserved'):
            continue
        seg = next(ch for ch in b['chunks'] if ch['start']==t)
        assert seg['gar']['goals']==d['goals'] and seg['noise_seed']==row['noise']
        out = np.array(row['generated'])
        assert np.allclose(out[:seg['end']-t],tr[1]['issued14'][t:seg['end']],rtol=0,atol=1e-6)
        goals = []
        for g in sorted(d['goals'],key=lambda x:x['slot']):
            j = g['offset']
            u = g['slot']-1
            y = np.array(g['values'])
            v = out[u,j:j+len(y)]
            arm = len(y)==6
            err = np.abs(v-y)
            executed = t+u < seg['end']
            if executed:
                assert tr[1]['known14'][t+u,j:j+len(y)].all()
            goals.append(dict(role=g['role'],step=t+u+1,slot=g['slot'],offset=j,arm=arm,
               error=round(float(np.degrees(err.max()) if arm else 100*err.max()),3),
               executed=executed,target=y.round(6).tolist(),generated=v.round(6).tolist()))
        original=key+f'/proposal-{t:04d}.npy'
        prop=None
        if original in z.namelist():
            old=np.load(io.BytesIO(z.read(original)),allow_pickle=False)
            prop=dict(deg=round(float(np.degrees(abs(old[:,:6]-out[:,:6])).max()),3),
                      jaw=round(float(100*abs(old[:,6]-out[:,6]).max()),3))
        events.append(dict(t=t,origin=d['first'],limit=seg['end'],reason=d['reason'],route=d['route'],
                           kind=row['outcome'],goals=goals,change=prop))
    assert (not events and common==a['steps']==b['steps']) or (events and common>=events[0]['t'])
    label = ('save' if b['ok'] else 'loss') if a['ok']!=b['ok'] else 'same' if b['ok'] else 'failed' if events else 'miss'
    start = events[0]['t'] if events else visits[0][0] if visits else 0
    def view(m):
        data=m['trace']
        at=min(start,len(data)-1)
        end=min(start+50,len(data))
        left = data[at:end,4]
        ii=np.flatnonzero(left>.05*100)
        release = at+int(ii[0]) if len(ii) else None
        return dict(ok=m['ok'],steps=m['steps'],peak=float(data[:,2].max()),end=data[-1].tolist(),
                    opening=release+1 if release is not None else None,
                    at_open=data[release].tolist()if release is not None else None,
                    after=data[end-1].tolist(), at_cut=data[start-1].tolist()if 0<start<=len(data) else None,
                    lift_next100=float(data[at:at+100,2].max()),max_shift100=float(data[:100,7].max()))
    item=dict(id=key,weight=c['w'],seed=c['seed'],label=label,common=common,focus=start,
              modes=[view(m) for m in c['modes']],all_scores=c['scores'],reviews=visits,events=events)
    for m in c['modes']:
        m['trace']=m['trace'].tolist()
        del m['chunks']
    return item

def report(path, output):
    with ZipFile(path) as z:
        cases = read(z,'cases.json')
        rows = [describe(z,c)for c in cases]
        assert len({r['id']for r in rows})==65
        assert sum(len(u['events'])for u in rows)==86
        assert sum(bool(u['events'])for u in rows)==61
        details={c['id']:c['modes']for c in cases}
        (output/'view146.json').write_text(json.dumps(details,separators=(',',':')))
        (output/'cases146.json').write_text(json.dumps(rows,separators=(',',':')))
        print('episodes',collections.Counter(r['label']for r in rows))
        for reason in sorted({r['events'][0]['reason']for r in rows if r['events']}):
            print(reason,collections.Counter(r['label']for r in rows if r['events'] and r['events'][0]['reason']==reason))

if __name__=='__main__':
    mode,source,target=sys.argv[1:]
    output=Path(target)
    output.mkdir(parents=True,exist_ok=True)
    if mode=='build':
        path=output/'traces146.zip'
        prepare(Path(source),path)
    elif mode=='report':
        path=Path(source)
    else:
        raise ValueError(mode)
    report(path,output)
