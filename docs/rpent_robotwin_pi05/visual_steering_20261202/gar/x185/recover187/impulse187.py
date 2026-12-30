"""Replay every accepted control at the original RT2 4 ms substep resolution."""
from cohort187 import *
import recoverwide_impulse as base
base.D=D
base.rows=lambda:read(D/'frozen.json')['items']
base.__file__=__file__
if __name__=='__main__':
    import traceback
    if len(sys.argv)>1:
        try:base.worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:base.main(12)
