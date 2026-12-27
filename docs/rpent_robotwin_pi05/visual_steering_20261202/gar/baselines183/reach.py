"""Test placement tolerances and drawer-first plans, without invoking a model."""
import numpy as np
from pathlib import Path
import os,sys,traceback
from world182 import init
import check_transport as check
from rtcase import bank
original=check.diagnostic
def vary(how):
    def plan(obj,bar,drawer):
        seq=original(obj,bar,drawer)
        if how=='open_first':
            return seq[3:7]+seq[:3]+seq[7:]
        if how=='cm_precision':
            return [(s[0],s[1].round(2),*s[2:]) if len(s)>2 else s for s in seq]
        if how=='center':
            seq[1]=('left',obj,90,0)
        elif how=='short_pull':
            seq[6]=('right',bar-[0,.12,0],0,-90)
            seq[8]=('left',drawer+[0,-.12,.139],90,0)
            seq[9]=('left',drawer+[0,-.12,.12],90,0)
        elif how=='higher':
            seq[8]=('left',drawer+[0,-.16,.158],90,0)
        elif how=='lower':
            seq[9]=('left',drawer+[0,-.16,.072],90,0)
        elif how=='vertical_release':
            seq.pop(9)
        elif how=='flat':
            seq[3]=('right',bar-[0,.06,0],0,0)
            seq[4]=('right',bar,0,0)
            seq[6]=('right',bar-[0,.16,0],0,0)
        elif how=='top_straight':
            seq.pop(0)
        else:raise ValueError(how)
        return seq
    return plan
if __name__=='__main__':
    try:
        init();b=bank()
        data=Path(sys.argv[1])
        for case in ['open_first','cm_precision','center','short_pull','higher','lower','vertical_release','flat','top_straight']:
            check.diagnostic=vary(case)
            for seed in sys.argv[4:]:
                print('TEST',case,int(seed),flush=True)
                check.run(b,data,int(seed),sys.argv[2],sys.argv[3]+'/'+case)
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
