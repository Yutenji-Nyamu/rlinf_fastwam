"""Create a self-contained comparison of the five-task schedule, coverage and saved losses."""
import sys,json,math
from pathlib import Path
HERE=Path(__file__).parent
def load(name):return json.loads((HERE/name).read_bytes())
def build(pulse):
    docs=load('budget182.json')
    amount=load('amount182.json')
    v=json.loads(Path(pulse).read_bytes())
    c=docs['checks']
    assert c['steps']==v['budget']==200000 and c['batch']==32
    def lr(x):
        if x<1000:return 2.5e-5*(x+1)/1001
        return 2.5e-6+1.125e-5*(1+math.cos(math.pi*x/v['budget']))
    assert all(abs(lr(int(k))-r)<1e-16 for k,r in c['curves'].items())
    assert 0<=v['saved']<=v['steps']<=v['budget']
    assert all(0<x<=v['saved'] and math.isfinite(y) and y>0 for x,y in v['loss'])
    if v['saved']:assert v['loss'][-1][0]==v['saved']
    payload=json.dumps(dict(snapshot=v,amount=amount,edges=c['edges'],batch=c['batch']),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=(HERE/'curve182.html').read_text(encoding='utf-8')
    assert template.count('__REPORT__')==1
    return template.replace('__REPORT__',payload)
if __name__=='__main__':
    out=Path(sys.argv[2])
    page=build(sys.argv[1])
    tmp=out.with_suffix('.partial')
    tmp.write_bytes(page.encode())
    tmp.replace(out)
