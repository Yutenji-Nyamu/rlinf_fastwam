from guard176 import *
def test():
    q=read(Q);k=checkpoint();history=poll()
    assert training(q,history) and live(q['pid'],'run174.py') and not released(Q.parent/'owner.lock')
    f=dict(q,stage='gar174_error')
    assert training(f,history)
    for z in ['gar174_eval','gar175_eval','gar174_complete','gar_other']:
        assert not training(dict(q,stage=z),history)
        assert not training(f,history+[dict(q,stage=z)])
    assert not training(dict(q,cards=[1,2]),history)
    n=0;delays=[]
    for _ in range(10):
        n,d=wait_time(k,k,n);delays.append(d)
    assert delays==[30,60,120,240,480,960,1800,1800,1800,1800]
    assert wait_time(k+500,k,n)==(1,30)
    assert needs(33000)!=needs(33500) and needs(66500)!=needs(66000)
    assert live(read(W/'next175.json')['pid'],'after175.py')
    print('verified',k,delays,needs(k),flush=True)
if __name__=='__main__':test()
