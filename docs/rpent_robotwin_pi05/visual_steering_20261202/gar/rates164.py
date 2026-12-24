"""Measured capture and encoding time. Do not equate extrapolated replay times with live evaluation."""
import os,sys,subprocess,json,time,statistics as st,re
import numpy as np
from plan158 import D,M,G,read,write
H=G/'handoff164'
def med(a):return round(st.median(a),5)
def metrics(lines):
    return dict(samples=len(lines),free_gib_min=round(min(r[1] for r in lines)/1024,2),
        used_gib_med=[round(st.median(r[k][0]for r in lines)/1024,2) for k in (2,3)],
        used_gib_peak=[round(max(r[k][0]for r in lines)/1024,2) for k in (2,3)],
        busy_pct=[round(st.mean(r[k][1] for r in lines),1)for k in (2,3)])
def passes(root,logs):
    blocks=[];count=total=0;setup=[]
    for p in logs:
        a=p.read_text(errors='replace').splitlines()
        last=0
        for line in a:
            if line.startswith('first '):last=0
            if line.startswith('done '):
                count+=1
                total+=int(line.split()[2])
            q=re.match(r'^\S+-\S+ (\d+) ([0-9.]+)$',line)
            if q:
                t=float(q.group(2))
                if last>0 and t>last:blocks.append((t-last)/50)
                last=t
        f=next((l for l in a if l.startswith('first ')),None)
        if f:setup.append(float(f.split()[-1]))
    return dict(lanes=len(logs),episodes=count,completed_ticks=total,first_s_median=med(setup),
                blocks50=len(blocks),sec_per_step_med=med(blocks),lanes_over_sec=round(len(logs)/med(blocks),3))
def timings():
    rows=[];parts=[]
    for f in (M/'unmarked148').glob('*.json'):
        ref=read(f)
        times=[(int(i),float(j))for i,j in re.findall(r'^step (\d+) (\d+\.\d+)',f.with_suffix('.log').read_text(errors='replace'),re.M)]
        assert times[0][0]==0 and ref['n']==ref['frames']-1
        a=times[0][1];b=f.stat().st_mtime
        assert ref['maximum']==0 and all(v[-1]==0 for v in ref['rgb_diff'].values())
        rows.append(dict(id=f.stem,n=ref['n'],start=a,end=b,elapsed=b-a,matched=len(ref['rgb_diff'])))
        parts.extend((v[1]-u[1])/100 for u,v in zip(times,times[1:])if v[0]-u[0]==100)
    assert len(rows)==50
    # Wall time covered by 1..8 simultaneously active replays, excluding gaps.
    pairs=sorted([(i['start'],1)for i in rows]+[(i['end'],-1)for i in rows])
    workers=0;duration=[0.]*12;past=pairs[0][0]
    for stamp,d in pairs:
        duration[workers]+=stamp-past;workers+=d;past=stamp
    total=sum(v['n']for v in rows);sec=sum(v['elapsed']for v in rows)
    assert total==26558
    replay=dict(episodes=len(rows),steps=total,compared=sum(v['matched']for v in rows),blocks100=len(parts),
            median_step_s=med(parts),sum_worker_s=round(sec,2),windows_s=[round(v,2)for v in duration[1:]],
            occupancy_fps=round(total/sum(duration[1:]),3),eight_worker_fps=round(total*8/sec,3))
    # Use only the two full 24-child waves with common launch deadlines.
    timestamps=[json.loads(x)for x in (D/'telemetry.jsonl').read_text().splitlines()]
    old=[]
    for end in ['23:42','00:12']:
        logs=[x for x in D.glob('*.log') if time.strftime('%H:%M',time.localtime(x.stat().st_mtime))==end]
        assert len(logs)==24
        t=max(x.stat().st_mtime for x in logs)
        old.append(dict(passes(D,logs),seconds=1800,**metrics([l for l in timestamps if t-1800<l[0]<t])))
    logs=sorted((G/'handoff162').glob('*.log'),key=lambda p:p.stat().st_mtime)[:16]
    current=[]
    for group in [logs[:8],logs[8:]]:
        times=[]
        for f in group:
            ends=[int(a.split()[-1])for a in (M/'front163.py.log').read_text().splitlines()
                  if ' '+f.stem+' 'in a and 'pending 0 'in a]
            times.append(ends[-1])
        current.append(dict(passes(G,group),lane_wall_s=times))
    wall=max(f.stat().st_mtime for f in logs)-read(G/'handoff162'/'capture-progress.json')['time']
    if wall<=0:wall=max(f.stat().st_mtime for f in logs)-1798082768.4293258
    return dict(head=replay,old24=old,resume8=current,resume8_elapsed_s=round(wall,2),
                resume8_ticks_s=round(sum(r['completed_ticks']for r in current)/wall,4))
def encoding():
    rows=[]
    for k in ['0-fast','281-careful','61-lift_high']:
        f=D/k/'rgb.npy'
        a=np.load(f,mmap_mode='r')
        b=a[:,0].tobytes()
        args=['/usr/bin/ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','320x240','-r','25',
              '-i','pipe:0','-an','-c:v','libx264','-crf','12','-preset','medium','-threads','2','-pix_fmt','yuv420p',
              '-movflags','frag_keyframe+empty_moov','-f','mp4','pipe:1']
        start=time.monotonic()
        buf=subprocess.run(args,input=b,stdout=subprocess.PIPE,check=True).stdout
        sec=time.monotonic()-start
        rows.append(dict(key=k,n=len(a),seconds=round(sec,4),size=len(buf)))
    return rows
if __name__=='__main__':
    x=timings();x['encoding']=encoding()
    write(M/'rates164.json',x)
    print(x)
