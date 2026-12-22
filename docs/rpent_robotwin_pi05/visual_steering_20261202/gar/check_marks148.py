"""Inspect the numbered disks in decoded video and check cue timing against original events."""
from pathlib import Path
import sys,subprocess,json,zipfile
import numpy as np
from PIL import Image, ImageDraw
from mark148 import hints
from concurrent.futures import ThreadPoolExecutor

here=Path(__file__).resolve().parent

def check(root,meta,projection,ff,key,extra):
    f=root/('marked-'+key+'.mp4')
    record=json.loads(f.with_suffix('.json').read_bytes())
    events=json.loads((meta/(key+'.json')).read_bytes())['events']
    touches=[b['t'] for a,b in zip(events,events[1:]) if a['limit']>=b['t']]
    if touches:assert record.get('exclusive'),key
    with zipfile.ZipFile(projection) as z:
        track=json.loads(z.read(key+'/pair.json'))['paths'][1]
    probes=sorted({t for e in events for t in [e['t'],*[a['step'] for a in e['goals'] if a['executed']]]})
    if not probes:probes=[0,150,240,699]
    selection='+'.join('eq(n\\,%d)'%t for t in probes)
    args=[str(ff),'-v','error','-nostdin','-threads','2','-i',str(f),'-vf','select='+selection,
          '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-']
    raw=subprocess.run(args,capture_output=True,check=True).stdout
    frames=np.frombuffer(raw,'u1').reshape(len(probes),480,1280,3)
    shown=[];visited=0
    for t,rgb in zip(probes,frames):
        d=ImageDraw.Draw(Image.new('RGB',(640,480)))
        places=hints(d,t,t,events,track,extra)
        e=next((w for w in reversed(events) if w['t']<=t),None)
        goals=[] if not e else [a for a in e['goals']if a['executed'] and
                           (a['arm'] or a['step']-12<=t<=a['step']+20)]
        assert len(places)==len(goals),(key,t,len(places),len(goals))
        if e:visited+=sum(a['step']==t for a in goals)
        # The badge ring is dark magenta. A marker must survive overlay order and H.264.
        for x,y in places:
            r,g,b=np.moveaxis(rgb[y-12:y+13,640+x-12:640+x+13].astype('i2'),-1,0)
            magenta=(abs(r-156)<55)&(g<58)&(abs(b-73)<42)&(r-g>70)
            shown.append(int(magenta.sum()))
            assert shown[-1]>92,(key,t,x,y,shown[-1])
    assert visited==sum(len(e['goals'])for e in events)
    return dict(id=key,transitions=touches,targets=visited,frames=probes,badges=len(shown),
                min_pixels=min(shown,default=None))

def main(site,meta,projection,ff,out,scope='all'):
    edge=json.loads((here/'edge148.json').read_bytes())
    ids=json.loads((here/'films148.json').read_bytes())
    if scope=='ready':ids=[k for k in ids if (site/('marked-'+k+'.json')).is_file()]
    with ThreadPoolExecutor(3)as pool:
        rows=list(pool.map(lambda k:check(site,meta,projection,ff,k,edge[k]),ids))
    totals={k:sum(len(r[k])if isinstance(r[k],list) else r[k] for r in rows)
             for k in ('frames','badges','targets','transitions')}
    if scope=='all':
        assert len(ids)==25 and totals['targets']==101 and totals['transitions']==5
        out.write_text(json.dumps(dict(summary=totals,rows=rows),indent=1)+'\n')
    print(len(ids),totals)

if __name__=='__main__':main(*map(Path,sys.argv[1:6]),*sys.argv[6:])
