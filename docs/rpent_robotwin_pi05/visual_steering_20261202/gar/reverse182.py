"""Diagnose whether an unsuccessful can-first reversal missed grasp, carry, the box, or release."""
from variant182 import *
def run(i):
    t=3
    meta=read(root(t,i)/'meta.json');raw=np.load(root(t,i)/'q.npy')
    for scale in (1,1.75,2.3):
        cmd,extra=change(meta,'reverse',scale,raw,None)
        with open(os.devnull,'w')as f,contextlib.redirect_stdout(f):
            info,x=play(t,i,cmd)
        l,r=[np.where(cmd[:,j]<.2)[0][-1]+1 for j in (6,13)]
        wh=x['w'][:,:3,:]
        print(i,scale,info['success'],info['stable'],l,r,len(wh),flush=True)
        for time in [0,r-38,r,r+22,l-10,l,l+22,len(wh)-1]:
            if 0<=time<len(wh):
                print(time,((wh[time,:2]-wh[time,2])*1000).round().astype(int).tolist(),flush=True)
        if info['success'] and info['stable']:return
if __name__=='__main__':
    init()
    for i in sys.argv[1:]:run(int(i))
    os._exit(0)
