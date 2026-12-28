"""Rebuild the local illustrated report. Pass a joint registry or the extracted frames JSON, then output HTML."""
from pathlib import Path
import csv,json,sys
def read_frames(source):
    if source.is_file():return json.loads(source.read_bytes())
    import io,base64
    import numpy as np
    from PIL import Image
    base=source
    folder={r['branch']:Path(r['folder']) for r in json.loads((base/'dense158/manifest159.json').read_bytes()) if r.get('group')=='104-handle'and r['t']==0}
    result={}
    for branch in (0,1):
     frames=np.load(folder[branch]/'rgb.npy',mmap_mode='r')
     assert frames.shape[1:]==(3,240,320,3)
     for step in [0,8,24,34,47,64]:
        for view in (0,2):
            b=io.BytesIO()
            Image.fromarray(frames[72+step,view]).save(b,format='PNG')
            result[str(branch)+'-'+str(step)+'-'+str(view)]=base64.b64encode(b.getvalue()).decode()
    return result
def render(source,output):
    root=Path(__file__).resolve().parent
    k=json.loads((root/'evidence/horizons185.json').read_bytes())
    z=k['tables']
    axes=json.loads((root/'evidence/axis185.json').read_bytes())['items']['104-handle-near']['values']
    names=['放入抽屉','交接积木','装罐提篮','双罐入盒','双手扫码']
    with (root/'evidence/stages185.csv').open(encoding='utf-8-sig')as f:
        rows=list(csv.reader(f))[1:]
    mid=json.loads((root/'runcheck182.json').read_bytes())['mid_follow']['tasks']
    vals=[mid[str(i)] for i in range(5)]
    tt=[[sum(int(r[4]) for r in rows if r[0]==names[i]),100*u['gain'],100*u['outside'],sum(int(r[7]) for r in rows if r[0]==names[i])] for i,u in enumerate(vals)]
    assert len(rows)==39 and sum(v[0]for v in tt)==778
    d=dict(when=[[label,*z['all'][t][:2],z['slot_101_160'][t][1],z['slot_101_160'][t][0]]for t,label in [('1','下一步'),('24','第 24 步'),('32','第 32 步'),('64','第 64 步'),('160','第 160 步'),('four_before','目标前 4 步'),('goal','目标步')]],gaps=k['near_handles']['104']['trace'],frames=read_frames(source),tasks=names,tot=tt,rows=rows,axes=axes)
    template=(root/'view185.html').read_text(encoding='utf8')
    output.write_text(template.replace('__DATA__',json.dumps(d,ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':render(Path(sys.argv[1]),Path(sys.argv[2]))
