"""Build independent training-label checks followed by a CPU reader validation of captured RGB."""
from cohort187 import *
import numpy as np
from semantic186 import digest
import recoverwide_check as check
from recoverwide_action import aligned as baseline
def labels(r,z,fk,encode,source='issued'):
    # Registered joint commands replayed as qpos have no native EE substep placeholder.
    # Keep their distinct provenance. Adapt only the old dispatch label.
    if r['prefix_type']=='qtarget_replay':
        assert not len(z['ee']) and r['control_space']=='qpos'
        proxy=dict(r,prefix_type='alternate_ik')
    else:proxy=r
    return baseline(proxy,z,fk,encode,source)
check.D=D;check.JOBS=D/'checks_issued';check.aligned=labels

def pending():
    fk=check.xd.FK();encode=check.encoder()
    for f in sorted((D/'candidate').glob('*.json')):
        r=read(f);raw=check.load(f.with_suffix('.npz'))
        assert digest(raw['act'])==r['control']and digest(raw['act'][r['cut']:])==r['suffix']
        rec=D/'issued'/f.name
        if rec.exists()and read(rec)['control']==r['control']:continue
        state,act=labels(r,raw,fk,encode)
        expected=encode(fk.ee(raw['act']))
        q=encode(fk.ee(raw['q']))
        assert np.array_equal(expected[r['cut']:],act)
        assert np.array_equal(q[r['cut']:-1],state)
        save(rec,dict(key=r['key'],t=r['t'],seed=r['seed'],control=r['control'],plain=digest(q[r['cut']+1:]),
                      observed=digest(state),encoded=digest(act),starts=len(state)))
    print('label receipts',len(list((D/'issued').glob('*.json'))))
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1]=='pending':pending()
    elif sys.argv[1]=='check':
        pending()
        import subprocess
        ps=[subprocess.Popen([sys.executable,'-Bu',str(Path(__file__)),str(i),'5'])for i in range(5)]
        assert all(x==0 for x in [p.wait() for p in ps])
        check.final()
    else:check.worker(*map(int,sys.argv[1:]))
