"""Native 30-step RT2 X-VLA over a private per-GPU socket. Keep scalar FP32 generation."""
import os
from pathlib import Path
import socket
import sys
import time
import numpy as np
from native48 import PANEL, read, noise_seed

HERE = Path(__file__).resolve().parent
M = HERE.parent
X = M/'x185b128'
R = M/'baseline183'
sys.path[:0] = list(map(str, [X/'evalext', X, R, M/'five182', M/'multi181']))
from inferrpc import send, receive


class Client:
    def __init__(self, card, rev):
        self.card = card
        self.rev = rev

    def predict(self, packed):
        req = packed['_collection_request']
        seed = noise_seed(req['task'], req['seed'], req['call'])
        assert seed == req['noise_seed']
        assert packed['images'].shape == (3,240,320,3) and packed['images'].dtype == np.uint8
        info = dict(rev=self.rev, req=req, text=packed['text'], ee=packed['ee'].tolist())
        path = Path(os.environ['NATIVE186_SOCKET'])/str(self.card)
        with socket.socket(socket.AF_UNIX) as c:
            c.settimeout(300)
            c.connect(str(path))
            send(c, info, packed['images'])
            meta, result = receive(c,np.float64,(30,36))
        assert meta['rev']==self.rev and meta['request']==req and np.isfinite(result).all()
        return dict(meta, action=result[:,:16].copy(), x20=result[:,16:].astype('f4'))


def serve(card, weights, fake=False):
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(card) and card in (5,6)
    if not fake:
        from xpolicy import X as NativeX, check_client
        check_client(R/'src/xvla')
        policy = NativeX(weights,'cuda:0')
    rev = read(PANEL)['weights']['weights']['model.safetensors']['sha256']
    counter = 0
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(Path(os.environ['NATIVE186_SOCKET'])/str(card)))
        listener.listen(48)
        while True:
            c,_=listener.accept()
            with c:
                c.settimeout(300)
                info,rgb=receive(c,np.uint8,(3,240,320,3))
                req=info['req']
                assert info['rev']==rev and req['noise_seed']==noise_seed(req['task'],req['seed'],req['call'])
                tic=time.monotonic()
                if fake:
                    x,u=np.zeros((30,20),'f4'),np.tile(info['ee'],(30,1))
                else:
                    x,u=policy.act(rgb,np.asarray(info['ee']).reshape(2,8),info['text'],req['noise_seed'])
                assert x.shape==(30,20) and u.shape==(30,16)
                counter+=1
                send(c,dict(rev=rev,request=req,batch_id=counter,batch_size=1,
                     gar_audit=dict(native=True,seconds=time.monotonic()-tic,steps=10)),
                     np.column_stack((u,x)).astype('f8'))
            if fake:return


def worker(key):
    import evalworker as ew
    import inspect,resource
    # Reuse the exact 185 simulator and logging. Change only the expected prediction length.
    src=inspect.getsource(ew.Tracer)
    assert src.count('q.shape==(160,16)')==1
    exec(compile(src.replace('q.shape==(160,16)','q.shape==(30,16)'),'<native tracer>','exec'),vars(ew))
    ew.Client=Client
    scene185=ew.scene
    def scene(*args,**kwargs):
        ep=scene185(*args,**kwargs)
        ep.task.actor_pose=True
        return ep
    ew.scene=scene
    if key=='check':
        assert ew.tasks==[r['task'] for r in read(PANEL)['tasks']]
        print('worker imports OK',ew.tasks)
        return
    lo,hi=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lo<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(hi,8192) if hi>0 else 8192,hi))
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    ew.serve(key)
    sys.stdout.flush()
    os._exit(0)


if __name__=='__main__':
    if sys.argv[1]=='policy':serve(int(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='serve':worker(sys.argv[2])
    else:raise ValueError(sys.argv[1:])
