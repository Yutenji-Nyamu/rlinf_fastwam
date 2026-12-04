"""Expose recorded TCP poses for the same real annotation frames; CPU only."""
import argparse,json
from pathlib import Path
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source
p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True);p.add_argument('--frames',required=True);a=p.parse_args()
r=json.loads(a.request.read_text());manifest=json.loads((a.request.parents[2]/'source_manifest.json').read_text())
source=next(s for s in manifest['sources'] if s['name']==r['task'])
_,_,_,_,native,_=episode_data(source,prepare_source(source),r['episode_index'])
frames=sorted(set(json.loads(a.frames)))
out={'coordinates':'world TCP [x,y,z,qw,qx,qy,qz]; meters; recorded, not semantic contact truth','frames':[]}
for frame in frames:
    at=int(native['indices'][frame]);out['frames'].append({'frame':frame,**{arm:[round(float(v),5) for v in native['arms'][arm]['tcp'][at]] for arm in ['left','right']}})
print(json.dumps(out,separators=(',',':')))
