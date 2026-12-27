"""Counterfactual controller check on a generated Fast-RUA program. Never counted as inference."""
from pathlib import Path
import json,os,sys,traceback
from agent import options,start,Episode
from command183 import parse_code
def test(a):
    b=start(a)
    row=json.loads(a.test.read_text())
    assert row['seed']==0
    cmds=row['commands']
    for mode in a.modes:
        ep=Episode(b,0,a.data,a.root/mode,False)
        try:
            grasp=False;skipped=0
            for cmd in cmds:
                name,args,kw=cmd
                if grasp and args and args[0]=='right':
                    if mode in ('retain','hold_time') or (mode=='release' and name=='goto'):
                        skipped+=1
                        if mode=='hold_time' and skipped==2:
                            # Match the skipped trajectory duration by holding both arms still.
                            ep.command('fast',('wait',[row['skipped_ticks']],{}),a.speed)
                        continue
                if name=='goto' and args[0]=='right' and args[1][1]<-.1:grasp=True
                ep.command('fast',cmd,a.speed)
                ep.log(cmd=cmd)
                if ep.stopped():break
            ep.finish(model='none',diagnostic=mode)
        finally:ep.close()
if __name__=='__main__':
    try:
        p=options();p.add_argument('--test',type=Path,required=True)
        test(p.parse_args());sys.stdout.flush();os._exit(0)
    except Exception:traceback.print_exc();sys.stderr.flush();os._exit(1)
