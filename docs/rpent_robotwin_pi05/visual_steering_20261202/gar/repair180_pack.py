"""Pack the complete recovery suffixes, preserve reset-to-branch inputs, index separately from GAR 174."""
from pathlib import Path
import hashlib,json,os,sys,time,zipfile
import numpy as np
Z=Path(__file__).resolve().parent
M=Z.parent
ROOT=Z/'newpool180'
PKG=Z/'gar174-recovery19.zip'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def one(p):
    row=read(p/'pass.json')
    n=row['stop'];cut=row['cut']
    assert row['key']==p.name and p==p.resolve() and row['step']==90000 and row['split']=='diagnosis'
    assert row['ok'] and row['hold'] and row['err']==0
    assert n+cut==row['n'] and row['starts']==list(range(n))
    rgb=np.load(p/'rgb.npy',mmap_mode='r'); q=np.load(p/'q.npy')
    assert rgb.shape==(n,3,240,320,3) and rgb.dtype==np.uint8
    assert q.shape==(n+1,14) and np.isfinite(q).all()
    with np.load(p/'execution.npz')as a:
        assert a['prefix'].shape==(cut,14) and a['commands'].shape==(n,14)
        assert a['full_state'].shape[0]==n+cut+1 and np.array_equal(a['full_q'][cut:].astype('f'),q)
        assert all(np.isfinite(a[k]).all()for k in a.files)
        with np.load(Z/'repairs'/(p.name+'.npz')) as raw:
            assert np.array_equal(np.concatenate((a['prefix'],a['commands'])),raw['commands'])
            delta_q=a['full_q']-raw['q']
            assert np.max(np.abs(delta_q))==row['q_error']
            changed=np.argwhere(delta_q).tolist()
            # A successful terminal control can end one jaw substep earlier in the separate RGB playback.
            if changed:
                assert changed==[[n+cut,6]] and row['q_error']<=0.02000001
                assert a['commands'][-1,6]==1 and min(a['full_q'][-1,6],raw['q'][-1,6])>.8
        d=abs(q[1:]-a['commands'])
        delta=float(d.max())
        exceptions=np.argwhere(d>1.e-5).tolist()
    events=row['stages_rebased']
    assert events[0][0]==0 and all(0<=t<n for t,k in events)
    st={k:t for t,k in events};goals=[]
    if 'retry'in st:
        assert st['retry']==24 and st['lift']==72
        goals.extend([[12,6],[24,0],[40,0],[56,0],[72,6],[92,0]])
    if 'lower'in st:
        goals.extend([[st['lower'],0],[n-1,0]])
    goals.append([n,6])
    goals=sorted(set((i,c) for i,c in goals if 0<i<=n))
    item=dict(key=row['key'],episode=-1,n=n,targets=goals,style='recovery',tag=row['route'],
              source=PKG.name,source_cut=cut,cut=0,stop=n,starts=row['starts'],text=row['text'],
              seed=row['seed'],stages=events,source_ckpt=row['step'],channel=row['ch'],split='diagnosis')
    report=dict(key=row['key'],seed=row['seed'],route=row['route'],source_cut=cut,steps=n,
                observations=3*n,targets=goals,q_error=row['q_error'],terminal_state_changes=changed,command_delta=delta,
                control_differences=exceptions,max_world_error=max(row['world_delta']))
    return row,item,report
def main():
    extra=[];report=[];rows=[]
    deadline=time.monotonic()+3600
    todo={f.stem for f in (Z/'repairs').glob('*.npz')}
    assert len(todo)==19
    with zipfile.ZipFile(PKG.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as out:
        while todo:
            assert time.monotonic()<deadline
            for key in sorted(todo):
                p=ROOT/key
                if not (p/'pass.json').is_file() or time.time()-(p/'pass.json').stat().st_mtime<1:continue
                row,item,rec=one(p)
                files=['pass.json','q.npy','rgb.npy','execution.npz']
                for name in files:
                    f=p/name
                    assert f.resolve()==f
                    out.write(f,key+'/'+name)
                rec['sha256']={k:sha(p/k)for k in files}
                rows.append(row);extra.append(item);report.append(rec)
                todo.remove(key);print(len(rows),key,rec['steps'],flush=True)
            if todo:time.sleep(4)
        for group in [rows,extra,report]:group.sort(key=lambda r:r['key'])
        out.writestr('candidates.json',json.dumps(rows,ensure_ascii=False,indent=1))
        out.writestr('manifest180.json',json.dumps(extra,ensure_ascii=False,indent=1))
    with zipfile.ZipFile(PKG.with_suffix('.partial'))as check:
        for r in report:
            for k,h in r['sha256'].items():
                with check.open(r['key']+'/'+k)as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    PKG.with_suffix('.partial').replace(PKG)
    prior=read(M/'round175/pool-next175.json')
    base=M/'dense158/manifest159.json'
    assert prior['summary']['parent_manifest_sha']==sha(base)
    rows=prior['additions']+extra
    assert len(rows)==28 and len(set(k['key']for k in rows))==28
    assert not {k['key']for k in rows}&{k['key']for k in read(base)}
    plus=sum(x['n']for x in extra)
    assert plus==2827
    summary=dict(episodes=498+len(rows),starts=116079+sum(x['n']for x in rows),new_starts=plus,
        new_rgb_images=3*plus,added_recoveries=len(rows),recovery_count=78+len(rows),active_run_unchanged=True,
        source='gar/180-diagnosis',holdout_policy='Original evaluation scenes. Keep separate from finalized scores.',
        parent_manifest_sha=sha(base),parent_additions_sha=sha(M/'round175/pool-next175.json'),
        zip_bytes=PKG.stat().st_size,zip_sha256=sha(PKG))
    (Z/'pool-next180.json').write_text(json.dumps(dict(summary=summary,additions=rows)))
    (Z/'repair180_index.json').write_text(json.dumps(dict(summary=summary,rows=report)))
    print(summary)
if __name__=='__main__':main()
