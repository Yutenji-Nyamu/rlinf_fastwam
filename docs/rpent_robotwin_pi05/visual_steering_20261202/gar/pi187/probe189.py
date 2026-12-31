"""Paired re-review on the PC, never commit a counterfactual answer into the server queue."""
import sys,os,re,json,base64,inspect,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pc189 import r
from notice189 import message
P=r.CACHE
Q=Path(__file__).resolve().parent
D=P/'constraint189'
def snapshots():
    groups={}
    files=sorted((P/'learn188').glob('*/*/result.json'),key=lambda x:x.stat().st_mtime)[:210]
    assert len(files)==210
    for f in files:
        t,s=map(int,f.parent.parent.name.split('-'))
        a=json.loads(f.read_bytes())
        prompt=(f.parent/'input.txt').read_text('utf8')
        assert hashlib.sha256(prompt.encode()).hexdigest()==a['prompt_sha']
        i=int(re.search('整局第([0-9]+)次',prompt)[1])
        left=int(re.search(r'Remaining budget (\d+)',prompt)[1])
        m=left-160*(10-i)
        if a['decision']!='direct' or m<=60:continue
        groups.setdefault((t,s),(t,s,f.parent,prompt,i,left,m))
    return list(groups.values())
def one(arg):
    (t,s,origin,prompt,i,left,m),mode=arg
    folder=D/f'{t}-{s}-{i}-{mode}'
    save=folder/'response.json'
    if mode:
        assert prompt.count('\n本题要点。')==1
        prompt=prompt.replace('\n本题要点。','\n'+message(left,10-i)+'\n本题要点。')
    if save.exists():
        v=json.loads(save.read_bytes())
    else:
        ns=dict(vars(r),schema=json.loads((origin/'schema.json').read_bytes()))
        src=inspect.getsource(r.ask)
        src=src[:src.index('    prompt=')]+"    prompt=x['text'];feedback='';v3=True\n"+src[src.index("    (folder/'input.txt')"):]
        exec(compile(src,'saved-image-review','exec'),ns)
        images=[base64.b64encode((origin/f'{k}.png').read_bytes()).decode()for k in range(4)]
        v=ns['ask'](dict(text=prompt,images=images),folder,t)
        r.put(save,v)
    assert v['prompt_sha']==hashlib.sha256(prompt.encode()).hexdigest()
    assert all((origin/f'{k}.png').read_bytes()==(folder/f'{k}.png').read_bytes() for k in range(4))
    return dict(t=t,s=s,turn=i,minimum=m,extra=bool(mode),choice=v['decision'],until=v['until'],
                infeasible=v['decision']=='direct' or 0<v['until']<m,inputs=v['usage']['input_tokens'])
if __name__=='__main__':
    rows=snapshots()
    print('unique cases',len(rows),[x[1]for x in rows],flush=True)
    if sys.argv[1:]==['run']:
        with ThreadPoolExecutor(8) as p:
            pairs=list(p.map(one,[(z,(j+k)%2)for j,z in enumerate(rows)for k in range(2)]))
        (Q/'notice189.json').write_bytes((json.dumps(pairs,indent=1)+'\n').encode())
        for b in (0,1):
            sub=[z for z in pairs if z['extra']==b]
            print('hint',b,'infeasible',sum(z['infeasible']for z in sub),'direct',sum(z['choice']=='direct'for z in sub),'input',sum(z['inputs'] for z in sub))
