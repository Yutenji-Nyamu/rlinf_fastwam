"""First blind review. No execution of model code or access to the scoring key."""
import ast,json,os,re,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
Y=Path.home()/'gar183'
from gate183 import C as BASE
SRC=BASE/'blind185a/inputs'
SECOND=os.environ.get('GAR_REVIEW_SECOND')=='1'
OUT=BASE/('blind185-geometry' if SECOND else 'blind185-responses')
def save(p,v):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,allow_nan=False,indent=2));t.replace(p)

def parse(text,kind):
    blocks=re.findall(r'\x60{3}(?:python|json)?\s*(.*?)\x60{3}',text,re.S|re.I)
    body=(blocks[-1] if blocks else text).strip()
    if kind=='pear':
        d=json.loads(body)
        if d.pop('version')!='v1':raise ValueError('version')
        how=d.pop('decision')
        if how=='accept' and not d:return []
        if how=='edit':return [d]
        raise ValueError('decision')
    t=ast.parse(body,mode='eval').body
    if isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and t.func.id=='print' and not t.keywords and len(t.args)==1:
        t=t.args[0] # unwrap a single display wrapper without executing model code
    if not (isinstance(t,ast.Call)and isinstance(t.func,ast.Attribute)and isinstance(t.func.value,ast.Name)
            and t.func.value.id=='draft' and not t.keywords):raise ValueError('draft only')
    a=[ast.literal_eval(x) for x in t.args]
    if t.func.attr=='accept' and a==['v1']:return []
    if t.func.attr=='edit' and len(a)==2 and a[0]=='v1' and isinstance(a[1],list) and 1<=len(a[1])<=4:return a[1]
    raise ValueError('edit')

def guides(folder,kind,points,arms):
    import numpy as np
    from tools183 import observe,pear_pose,pear_state,link,angles,TOOL
    def vec(v):
        a=np.asarray(v,dtype=float)
        if a.shape!=(3,)or not np.isfinite(a).all():raise ValueError('vector')
        return a
    with np.load(folder/'visible.npz',allow_pickle=False)as z:q=z['proposal']
    out=[];seen=set()
    for d in points:
        i=('left','right').index(d['arm']);s=d['slot'];extra=set(d)-{'arm','slot'}
        if type(s)!=int or not 1<=s<=160:raise ValueError('slot')
        off=7*i
        if extra=={'opening'}:
            v=float(d['opening'])
            if not 0<=v<=1:raise ValueError('gripper')
            col=off+6;values=[v]
        else:
            old=q[s-1,off:off+7]
            p,r,o=observe(arms[i],old)
            if kind=='pear':
                row=pear_state(p,r,o)
                if extra=={'delta_cm'}:row[:3]+=vec(d['delta_cm'])
                elif extra=={'delta_rpy_rad'}:row[3:6]+=vec(d['delta_rpy_rad'])
                else:raise ValueError('pear fields')
                p,r,_=pear_pose(row)
            else:
                if 'xyz'not in extra or extra-{'xyz','pitch','yaw','roll'}:raise ValueError('fast fields')
                p=vec(d['xyz'])
                if len(extra)>1:r=link(*vec([d.get(k,v)for k,v in zip(('pitch','yaw','roll'),angles(r))]))
            a,ep,er=arms[i].ik(p,r,old[:6],pad=TOOL,max_iter=48)
            if not np.isfinite([*a,ep,er]).all()or ep>.003 or er>.03:raise ValueError('IK residual')
            col=off;values=a.tolist()
        if (s,col) in seen:raise ValueError('duplicate slot')
        seen.add((s,col));out.append(dict(slot_1based=s,column_0based=col,values=values))
    return out

def worker(kind,dry):
    import numpy as np
    from arm183 import load
    from review185 import load_chat
    import dialog
    arms=load(BASE/'caseP1/card5/example-0/kinematics.npz')
    ids=json.loads((SRC/'index.json').read_bytes())
    assert len(set(ids))==28
    if dry:
        assert parse('draft.accept("v1")','fast')==[]
        assert parse('{"version":"v1","decision":"accept"}','pear')==[]
        try:parse("draft.edit('v1',sum([1]))",'fast')
        except ValueError:pass
        else:raise AssertionError('nonliteral code')
    dest=OUT/kind
    if not dry:dest.mkdir(exist_ok=True,parents=True)
    chat=dialog.Chat(Y/'models'/kind,'cpu' if dry else 'cuda:0',prepare=not dry)
    dialog.make_messages=lambda system,turns:turns
    total=0
    for idx in ids:
        assert re.fullmatch('[0-9a-f]{12}',idx)
        folder=SRC/idx
        messages=load_chat(folder,kind)
        if SECOND:
            from inspect185 import focus
            messages=focus(folder,kind,messages)
        if dry:
            n=dialog.tokenize(chat.proc,messages)['input_ids'].shape[-1]
            assert 0<n<15000 and len(messages)==2
            with np.load(folder/'visible.npz')as z:xyz=z['xyz'][40,0].tolist()
            d=dict(slot=40,arm='left')
            if kind=='fast':d['xyz']=xyz
            else:d['delta_cm']=[0,0,0]
            assert guides(folder,kind,[d],arms)[0]['column_0based']==0
            assert guides(folder,kind,[dict(arm='right',slot=160,opening=1)],arms)[0]['column_0based']==13
            total=max(n,total);continue
        path=dest/(idx+'.json')
        if path.exists():continue
        record=chat.respond(dict(turns=messages,system=messages[0]['content'],limit=420 if SECOND else 320,effort='off'))
        try:
            pts=parse(record['answer'],kind)
            record['guides']=guides(folder,kind,pts,arms)
            record['verdict']='edit' if pts else 'accept'
        except (ValueError,TypeError,KeyError,AttributeError,SyntaxError,OverflowError,IndexError) as e:
            record.update(verdict='invalid',error=str(e)[:80])
        save(path,record)
        print(kind,idx,record['verdict'],record['sec'],flush=True)
    if dry:print(kind,'validated',len(ids),'max input tokens',total)
def run(dry):
    from gate183 import close,A,read,C
    from cases183 import V
    assert BASE==C
    procs={};start=time.monotonic()
    if not dry:
        assert read(A/'foreground.json')['name']=='review185' and read(A/'foreground.json')['pid']==os.getppid()
        assert read(A.parents[1]/'handoff182/joint/scores/done.json')['rollouts']==5760
        OUT.mkdir(exist_ok=True)
    try:
        for card,kind in [(5,'fast'),(6,'pear')]:
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[Y/'qfix',Y/'q5',R/'src/ora'])),
                CUDA_VISIBLE_DEVICES='' if dry else str(card),PYTHONNOUSERSITE='1',
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(Y/'cache'),
                OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
            with (R/f'review-{kind}-{"dry" if dry else "gpu"}.log').open('ab')as f:
                procs[kind]=subprocess.Popen([V,'-Bu',__file__,'worker',kind,str(int(dry))],cwd=R,
                        stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
        while any(p.poll() is None for p in procs.values())and time.monotonic()-start<720:time.sleep(1)
    finally:
        for p in procs.values():close(p)
        records={k:dict(rc=p.returncode,outputs=len(list((OUT/k).glob('*.json'))))for k,p in procs.items()}
        print(records,flush=True)
        if not dry:save(OUT/'summary.json',dict(seconds=time.monotonic()-start,models=records))
    if any(x['rc']!=0 for x in records.values()):raise SystemExit(1)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],bool(int(sys.argv[3])))
    elif sys.argv[1] in ('dry','run'):run(sys.argv[1]=='dry')
    else:raise ValueError('dry or run')
