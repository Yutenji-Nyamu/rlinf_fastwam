"""CPU-only contract test for both the live reviewer and the resident CLI path."""
import ast,sys,types
from unittest.mock import patch
from pathlib import Path
import trial192 as tr
import frames192
a=tr.a
def verify():
    frames192.check()
    candidate=tr.W/'selected192.json'
    if candidate.exists():
        sig=a.w.read(candidate)['variant']
        assert len(sig)==5 and set(sig)<=set(('brief','refine','original','anchor','repeat','grip'))
        face=a.live_driver(True)
        for t in range(5):
            prompt=face.prompt(t,0,'production')
            assert (not prompt)==(sig[t]=='original')
        assert face.variant=='production' and a.REVIEW_PROFILE in face.run.__code__.co_consts
        assert 'budget12' in face.run.__code__.co_names
        assert tr.prompt(2,120,'grip')==tr.prompt(2,120,'pivot')
        assert tr.prompt(4,160,'production')==tr.prompt(4,160,'brief')
        import sight192
        m=dict(arm='right',slot=57,closing=[.23,.011,.789],center=[.241,.011],base=.740,rim=.835,mm=11.8)
        with patch.object(sight192,'measure',return_value=[m]),patch.object(a.w,'save'),patch.object(tr,'highlift',return_value=True):
            assert tr.prompt(2,0,'grip',cam=1,out=tr.W)==sight192.cylinder([m])
            m['mm']=7
            assert tr.prompt(2,0,'grip',cam=1,out=tr.W)==tr.prompt(2,0,'brief')
            assert tr.prompt(2,0,'repeat',cam=1,out=tr.W)!=tr.prompt(2,0,'brief')
    for step in (0,100,300,650,699):
        for used in range(12):
            b=tr.budget12(step,700,used)
            assert b['episode_call']==used+1 and b['remaining_total']==11-used
            assert b['block_max']==3 and 0<=b['remaining_here']<=2
    try:tr.budget12(600,700,12);raise AssertionError
    except ValueError:pass
    # Exercise the real loader call signature without constructing a scene or a GPU context.
    raw=a.w.read
    def stub(p):return [] if p.name=='keys.json' else raw(p)
    with patch.dict(sys.modules,{'vulkan182':types.SimpleNamespace(init_sapien=lambda *x:None)}), \
         patch.object(a.w,'read',stub),patch.object(tr.os,'_exit',sys.exit), \
         patch.object(sys,'argv',['trial192.py','client',str(tr.folder('refine')),'0']):
        try:tr.run('refine')
        except SystemExit as s:assert s.code==0
        assert sys.modules['review10driver'].variant=='refine'
    print('3/12 and resident checked')
if __name__=='__main__':verify()
