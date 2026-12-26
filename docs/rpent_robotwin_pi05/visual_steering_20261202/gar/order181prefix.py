"""Reuse verified frames only for the exact command prefix of a successful same-seed reference."""
import hashlib,json
import numpy as np

def reuse(root,seed,act,q,world):
    d=root/f'{seed}-carry-0'
    if not (d/'pass.json').exists():return None,0
    checks=json.loads((d/'pass.json').read_bytes())
    if not(checks['seed']==seed and checks['success']and checks['settled']):return None,0
    with np.load(d/'execution.npz')as prev:
        cmd=prev['commands'];physical=prev['physical']
    if cmd.dtype!=act.dtype or hashlib.sha256(cmd.tobytes()).hexdigest()!=checks['control']:return None,0
    n=min(len(cmd),len(act))
    delta=(act[:n].view('u1').reshape(n,-1)!=cmd[:n].view('u1').reshape(n,-1)).any(1)
    t=int(np.argmax(delta)) if delta.any() else n
    if t<12 or not np.array_equal(q[:t+1],np.load(d/'q.npy')[:t+1]):return None,0
    if not np.array_equal(physical[:t,:6],world[1:t+1].reshape(t,6)):return None,0
    h=hashlib.sha256()
    with (d/'rgb.npy').open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    if h.hexdigest()!=checks['sha']['rgb.npy']:return None,0
    return np.load(d/'rgb.npy',mmap_mode='r'),min(t,len(act)-1)
