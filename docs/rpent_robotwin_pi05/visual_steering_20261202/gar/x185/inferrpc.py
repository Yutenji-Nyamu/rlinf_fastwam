"""Local-only batched X-GAR bridge. All decisions carry the revision and the noise seed."""
import json, os, socket, struct
import numpy as np

def send(conn, info, array):
    raw = json.dumps(info,allow_nan=False).encode()
    conn.sendall(struct.pack("!I",len(raw))+raw)
    conn.sendall(memoryview(np.ascontiguousarray(array)).cast("B"))

def exactly(conn,n):
    buf=bytearray(n)
    view=memoryview(buf)
    while view:
        m=conn.recv_into(view)
        if not m:raise EOFError("closed X185 socket")
        view=view[m:]
    return buf

def receive(conn, dtype, shape):
    n=struct.unpack("!I",exactly(conn,4))[0]
    if n>65536:raise ValueError(n)
    info=json.loads(exactly(conn,n))
    raw=exactly(conn,int(np.prod(shape))*np.dtype(dtype).itemsize)
    return info,np.frombuffer(raw,dtype).reshape(shape)

class Client:
    def __init__(self,card,rev):
        self.socket=os.environ['X185_SOCKET']+'/'+str(card)
        self.rev=rev

    def predict(self,packed):
        req=packed['_collection_request']
        info=dict(rev=self.rev,req=req,text=packed['text'],ee=packed['ee'].tolist())
        assert packed['images'].shape==(3,240,320,3) and packed['images'].dtype==np.uint8
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(300)
            conn.connect(self.socket)
            send(conn,info,packed['images'])
            reply,out=receive(conn,np.float64,(160,36))
        assert reply['rev']==self.rev and reply['request']==req
        return dict(reply,action=out[:,:16].copy(),x20=out[:,16:].astype(np.float32))
