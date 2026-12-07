"""CPU regression: a transient encoding error must neither repeat robot motion nor lose the sample."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
from size_dev_recovery import read, run_bounded, save


def check(failures, physical_failure=False):
    with tempfile.TemporaryDirectory() as root:
        base=Path(root)
        source=base/"evaluation/round/teacher/A/seed-372001"
        out=base/"dev-recovery"
        save(source/"result.json",dict(seed=372001,condition="A",native_success=False))
        calls=[]
        def fake(cmd,**kwargs):
            mode=cmd[cmd.index("--worker")+1]
            attempt=Path(cmd[-1])
            calls.append(mode)
            if mode=="native":
                if physical_failure:
                    save(attempt/"case-review.json",{"reason":"physical"})
                    raise subprocess.CalledProcessError(1,cmd)
                save(attempt/"native-success.json",{"native_success":True})
            elif mode=="case":
                save(attempt/"agent-review.json",{"retry":False})
            elif calls.count("pack")<=failures:
                raise subprocess.CalledProcessError(1,cmd)
            else:
                save(attempt/"admitted.json",{"scene":"policy-372001","root":"test-joint","offset":0,"spans":[[0,1]]})
        args=SimpleNamespace(dev=source.parent,output=out,limit=1,gpu=5,timeout=10)
        with patch("size_dev_recovery.source_data",return_value=({},None,None)),patch("size_dev_recovery.trace_entry",return_value={"prefix":1}),patch("size_runtime.environment",return_value={}),patch("size_runtime.setting",return_value="fake"),patch("subprocess.run",side_effect=fake):
            try:
                run_bounded(args)
                passed=True
            except RuntimeError:
                passed=False
        return passed,calls,len(read(out/"pool.json")["recovery"])


def check_earlier_state(physical_success):
    from size_dev_recovery import read, recover_one, save
    with tempfile.TemporaryDirectory() as scratch:
        root=Path(scratch)
        source=root/'rollout'
        save(source/'result.json',{'seed':1})
        calls=[]
        def worker(cmd,**kwargs):
            mode=cmd[cmd.index('--worker')+1];attempt=Path(cmd[-1]);prefix=read(attempt/'entry.json')['prefix']
            calls.append((mode,prefix))
            if mode=='native' and (prefix==450 or not physical_success):
                save(attempt/'case-review.json',{'stage':{'stage':'place_actor','block':'middle'},'reason':'IK_FAIL'})
                raise subprocess.CalledProcessError(1,cmd)
            if mode=='native':save(attempt/'native-success.json',{'seed':1,'native_success':True,'source':str(source)})
            if mode=='case':save(attempt/'agent-review.json',dict(retry=True,arm='left',block='middle',contact_id=-1,use_seeded_slots=False))
            if mode=='pack':save(attempt/'admitted.json',{'scene':'case'})
        earlier=dict(prefix=419,original_prefix=450,block='middle',arm='right',reason='before_misplacement')
        with (patch('size_dev_recovery.earlier_grasp_entry',return_value=earlier),patch('size_runtime.environment',return_value={}),
              patch('size_runtime.setting',return_value='fake'),patch('subprocess.run',side_effect=worker)):
            answer=recover_one(source,root/'case',{'prefix':450},5)
        return answer['status'],calls


if __name__=="__main__":
    assert check(1)==(True,["native","pack","pack"],1)
    assert check(2)==(False,["native","pack","pack"],0)
    assert check(0,True)==(True,["native","case"],0)
    assert check_earlier_state(True)==('recovered',[('native',450),('native',419),('pack',419)])
    assert check_earlier_state(False)==('teacher_unsolved',[('native',450),('native',419),('case',419)])
    print('5/5 recovery checks passed, including earlier-stage success without Codex and deduplicated retries.')
