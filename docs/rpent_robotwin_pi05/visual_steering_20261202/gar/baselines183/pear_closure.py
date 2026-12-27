"""Post-hoc PEAR diagnostic: hold the network's parameters fixed and change the closure timing.
The diagnostic is not an inference result. It is never imported by the live controller.
"""
from copy import deepcopy
import json,sys,traceback,os
import numpy as np
from pathlib import Path
from physical import Episode,save
from command183 import parse_delta,pear_dict
from rtcase import bank
from world182 import init

def parts(cmd):
    # Only the right arm and its gripper should have been requested in this test.
    assert cmd['right_gripper']['width']==-9 and 5<cmd['right_arm']['x']<7
    assert not any(cmd['left_arm'].values())and not cmd['left_gripper']['width']
    motion=deepcopy(cmd);motion['right_gripper']['width']=0
    close=pear_dict(np.zeros((2,7)))
    close['right_gripper']['width']=cmd['right_gripper']['width']
    return (motion,close)

def run(data,source,output):
    init()
    b=bank()
    info=json.loads((source/'result.json').read_bytes())
    assert info['model']=='pear' and info['mode']=='landmarks' and not info['success']
    speed=json.loads((source/'setup.json').read_bytes())['speed']
    rows=[json.loads(line)for line in (source/'events.jsonl').read_text().splitlines()]
    cmds=[parse_delta(t['info']['answer'])for t in rows if t['commands']]
    assert [t['commands'] for t in rows if t['commands']]==[[c]for c in cmds]
    tests=[]
    for how in ('as_recorded','separate'):
        ep=Episode(b,info['seed'],data,output/how,False,False)
        try:
            for i,cmd in enumerate(cmds):
                for c in (parts(cmd) if i==1 and how=='separate' else (cmd,)):
                    ep.command('pear',c,speed)
                    if ep.stopped():break
                if i==2:
                    early=(ep.trace[0][44]-ep.trace[-1][44])*1000
                if ep.stopped():break
            if how=='as_recorded':
                control=np.load(source/'control.npz')
                assert np.allclose(ep.actions,control['actions'],atol=1e-6,rtol=0)
                assert np.allclose(ep.trace,control['diagnostic'],atol=1e-5,rtol=0)
            ok=ep.finish(model='none',diagnostic='closure-'+how)
            post=np.load(ep.out/'control.npz')['post']
            tests.append(dict(variant=how,seed=ep.seed,steps=len(ep.actions),drawer_pulled_mm=round(float(early),3),
                 horizontal_offset_mm=((post[40:42]-post[43:45])*1000).round(3).tolist(),
                 success_and_stable=ok))
            print('CLOSURE',tests[-1],flush=True)
        finally:ep.close()
    save(output/'result.json',tests)
    return tests
if __name__=='__main__':
    try:
        tests=run(*map(Path,sys.argv[1:4]))
        if len(sys.argv)==5:save(Path(sys.argv[4]),tests)
        sys.stdout.flush();os._exit(0)
    except Exception:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
