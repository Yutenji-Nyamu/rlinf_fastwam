"""One control on the same 28 PEAR prompts. No scores, seed or future views."""
import os,json,sys,time
from pathlib import Path
from inspect185 import focus
from blindrun185 import R,SRC,BASE,Y,save,parse,guides

def main():
    from arm183 import load
    from review185 import load_chat
    import dialog
    import numpy as np
    test=sys.argv[1:] == ['check']
    if not test:
        assert sys.argv[1:]==['run'] and os.environ.get('CUDA_VISIBLE_DEVICES') in ('5','6')
        from gate183 import A,read
        fg=read(A/'foreground.json')
        if fg['name']=='review185':
            assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
            assert len(list((BASE/'blind185-geometry/fast').glob('*.json')))==28
            assert time.time()-fg['time']<660
        else:assert fg['name']=='review185_compact'
    arms=load(BASE/'caseP1/card5/example-0/kinematics.npz')
    out=BASE/'blind185-compact/pear'
    model=dialog.Chat(Y/'models/pear','cpu' if test else 'cuda:0',prepare=not test)
    dialog.make_messages=lambda system,turns:turns
    ids=json.loads((SRC/'index.json').read_bytes())
    assert len(set(ids))==len(ids)==28
    lengths=[]
    for tag in ids:
        if not test and fg['name']=='review185':
            if time.time()-fg['time']>648 or read(A/'foreground.json')['name']!='review185':break
        root=SRC/tag
        messages=focus(root,'pear',load_chat(root,'pear'),compact=True)
        assert 'Briefly state' not in str(messages[0]['content'])
        if test:
            n=dialog.tokenize(model.proc,messages)['input_ids'].shape[-1]
            assert 0<n<15000
            lengths.append(n)
            continue
        out.mkdir(exist_ok=True,parents=True)
        path=out/(tag+'.json')
        if path.is_file():continue
        record=model.respond(dict(turns=messages,system=messages[0]['content'],limit=112,effort='off'))
        try:
            pts=parse(record['answer'],'pear')
            record['guides']=guides(root,'pear',pts,arms)
            record['verdict']='edit' if pts else 'accept'
        except (ValueError,TypeError,KeyError,AttributeError,SyntaxError,OverflowError,IndexError) as exc:
            record.update(verdict='invalid',error=str(exc)[:80])
        save(path,record)
        print(tag,record['verdict'],record['sec'],flush=True)
    if test:print('cpu',len(lengths),min(lengths),max(lengths))
if __name__=='__main__':main()
