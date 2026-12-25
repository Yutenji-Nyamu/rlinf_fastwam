"""Can a positive visual alarm stand in for a regrasp command? Only score, no commands are issued."""
from observations177 import np,O,json
from collections import Counter
from geometry177 import gates
def alarm(q,l,obs,w):
    r=gates(q,l,obs,w)
    edge,sharp,color=w.T
    # A visually closed gap with no object texture around it.
    clear=(edge>=250)&(edge<285)&(sharp<30)&(color<100)
    return r['parked']&clear
def test(tag):
    with np.load(O/f'{tag}.npz')as a:
        q,l,obs,z=[a[k] for k in ['q','left','obs','z']]
    w=np.load(O/f'{tag}_patch.npy')
    signal=alarm(q,l,obs,w)&(z[:,9]=='0')
    change=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    empty=(z[:,5]=='empty_grip')
    return dict(positive=int(signal.sum()),regrasp_command=int((signal&empty&change).sum()),old_reason=int((signal&empty).sum()),
        old_responses=int((empty&change).sum()),other=int((signal&~change).sum()),modes=dict(Counter(z[signal,6])),
        examples=z[signal&~change,:7][:2].tolist())
if __name__=='__main__':
    (O/'risks177.json').write_text(json.dumps({tag:test(tag) for tag in ('panel','prior','early')}))
