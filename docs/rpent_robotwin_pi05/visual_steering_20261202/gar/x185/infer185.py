"""Fixed-width EE action service. No policy or GPU import from simulation workers."""
import os, sys, socket, time, threading, queue, traceback
from pathlib import Path
import numpy as np
from inferrpc import receive,send
X=Path(__file__).resolve().parent
BASE=X.parents[1]/'handoff182/x185'
sys.path.insert(0,str(X.parent/'baseline183'))
from xpolicy import decode

def sparse(fk,goals):
    from xmodel import encode
    values=np.zeros((160,20),np.float32)
    bits=np.zeros_like(values,bool)
    if not goals:return values,bits
    q=np.zeros((len(goals),14),np.float64)
    for i,g in enumerate(goals):
        c=g['offset']
        assert c in (0,6,7,13) and 1<=g['slot']<=160
        assert len(g['values'])==(1 if c in (6,13) else 6)
        q[i,c:c+len(g['values'])]=g['values']
    ee=encode(fk.ee(q))
    for i,g in enumerate(goals):
        j=g['slot']-1
        sl={0:slice(0,9),7:slice(10,19),6:slice(9,10),13:slice(19,20)}[g['offset']]
        if bits[j,sl].any():raise ValueError('overlapping goals')
        values[j,sl]=ee[i,sl]
        bits[j,sl]=True
    return values,bits

def predict(engine,fk,items,width):
    import torch
    styles={5:'normal',6:'fast',7:'careful',8:'lift_high'}
    noise=[];goals=[];masks=[];texts=[];inputs=[];images=[]
    for info,image in items:
        req=info['req']
        gar=req['gar']
        texts.append('Style: '+styles[gar['channel']]+'. '+info['text'])
        noise.append(torch.randn(160,20,generator=torch.Generator().manual_seed(req['noise_seed'])).numpy())
        inputs.append(info['ee'])
        target,mask=sparse(fk,gar['goals'])
        goals.append(target);masks.append(mask);images.append(image)
    def batch(seq):return np.stack(seq+[seq[-1]]*(width-len(seq)))
    x=engine.predict(batch(images),batch(inputs),texts+[texts[-1]]*(width-len(items)),
                     batch(noise),batch(goals),batch(masks))
    assert x.shape==(width,160,20) and np.isfinite(x).all()
    out=np.concatenate([decode(x).reshape(width,160,16),x],axis=-1)
    assert np.isfinite(out).all()
    return out[:len(items)]

def serve(ckpt,revision):
    from xmodel import Engine
    from xdata import FK
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert card in (5,6)
    engine=Engine(BASE/'base',Path(ckpt),device='cuda:0')
    fk=FK(BASE/'kinematics.npz')
    sock=socket.socket(socket.AF_UNIX)
    sock.bind(os.environ['X185_SOCKET']+'/'+str(card))
    sock.listen(24)
    incoming=queue.Queue()
    def listen():
        while True:
            conn,_=sock.accept()
            conn.settimeout(300)
            try:
                info,image=receive(conn,np.uint8,(3,240,320,3))
                if info['rev']!=revision:raise ValueError('checkpoint mismatch')
                incoming.put((conn,info,image))
            except Exception:
                traceback.print_exc()
                conn.close()
    threading.Thread(target=listen,daemon=True).start()
    width=12
    print('ready',card,revision,flush=True)
    batch=0
    while True:
        rows=[incoming.get()]
        end=time.monotonic()+.030
        while len(rows)<width:
            try:rows.append(incoming.get(timeout=max(0,end-time.monotonic())))
            except queue.Empty:break
        tic=time.monotonic()
        batch+=1
        data=predict(engine,fk,[(info,img) for _,info,img in rows],width)
        wall=time.monotonic()-tic
        print('batch',batch,len(rows),wall,flush=True)
        for (conn,info,_),out in zip(rows,data):
            with conn:
                try:
                    send(conn,dict(batch_id=batch,batch_size=len(rows),request=info['req'],rev=revision,
                        gar_audit=dict(network_rows=width,seconds=wall)),out)
                except OSError:traceback.print_exc()
if __name__=='__main__':
    serve(*sys.argv[1:])
