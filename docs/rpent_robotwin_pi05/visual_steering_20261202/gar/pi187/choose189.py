"""Forced selection between the last three real archived drafts. This is not a new closed loop."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,re,inspect,base64
from pc189 import r
from lesson189 import tasknotes
Q=Path(__file__).resolve().parent
D=r.CACHE/'pick189'
def scenes(t,s):
    a={}
    for f in (r.CACHE/'pure188'/f'{t}-{s}').glob('*/input.txt'):
        txt=f.read_text('utf8')
        g=re.search('Executed 0 commands.*?Draft v([1-9])',txt)
        if g:a[int(g[1])-1]=f
    assert sorted(a)==list(range(6))
    for i in range(3):assert len({(f.parent/f'{i}.png').read_bytes()for f in a.values()})==1
    return a
def execute(args):
    t,s,last,verbose=args
    files=scenes(t,s)
    indices=list(range(last-2,last+1))
    folder=D/f'{t}-{s}-{last}-{verbose}'
    src=inspect.getsource(r.ask)
    src=src[:src.index('    prompt=')]+"    prompt=x['text'];feedback='';v3=True\n"+src[src.index("    (folder/'input.txt')"):]
    schema=dict(type='object',additionalProperties=False,properties=dict(pick=dict(type='integer',minimum=0,maximum=2),
              note=dict(type='string')),required=['pick','note'])
    ns=dict(vars(r),schema=schema)
    exec(compile(src,'choice-only','exec'),ns)
    prompt=['前三张是同一时刻的真实相机，后三张依次是候选0、1、2的动作投影，均未执行。机器人关节位置未知的部分用相机核对。选最可能正确的一份执行，按0、1、2编号。简要指出可见证据。',tasknotes(t)]
    for k,j in enumerate(indices):
        lines=files[j].read_text('utf8').splitlines()
        if k==0:
            prompt+=[u for u in lines if u.startswith(('Task:','Rows are'))]
            prompt+=['开度1张开、0闭合。位置以米计，左右手均是指垫中心。']
        prompt+=['候选'+str(k)]
        prompt.extend(re.sub('Draft v[0-9]+. ','',line)for line in lines if line.startswith(('Executed ','Current style '))or (line.startswith('[')and verbose))
    images=[files[last].parent/f'{j}.png'for j in range(3)]+[files[j].parent/'3.png'for j in indices]
    payload=dict(text='\n'.join(prompt),images=[base64.b64encode(f.read_bytes()).decode()for f in images])
    save=folder/'response.json'
    if not save.is_file():
        v=ns['ask'](payload,folder,t)
        r.put(save,v)
    v=json.loads(save.read_bytes())
    return dict(t=t,s=s,trio=indices,with_rows=bool(verbose),picked=indices[v['pick']],tokens=v['usage']['input_tokens'])
if __name__=='__main__':
    work=[(t,s,last,k) for t,s in [(1,74),(4,490)] for last in range(2,6)for k in (0,1)]
    for t,s in [(1,74),(4,490)]:scenes(t,s)
    if sys.argv[1:]==['run']:
        with ThreadPoolExecutor(8)as p:rows=list(p.map(execute,work))
        truth={r['t']:r['trials']for r in json.loads((Q/'events189.json').read_bytes())}
        for z in rows:
            def ok(k):
                trial=truth[z['t']][k]
                return trial['peak'][0]>100 if z['t']==1 else trial['success']
            z.update(last_ok=ok(z['trio'][-1]),pick_ok=ok(z['picked']))
        (Q/'choose189.json').write_bytes((json.dumps(rows,indent=1)+'\n').encode())
        for v in (False,True):
            subset=[(z['picked'],z['last_ok'],z['pick_ok'])for z in rows if z['with_rows']==v]
            print(v,subset)
