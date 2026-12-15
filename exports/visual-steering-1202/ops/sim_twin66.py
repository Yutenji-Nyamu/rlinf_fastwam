"""Use the same saved body poses and views as the prior trial on the free evaluation GPU."""
from sim_width65 import s,HERE,Path,sys,os
from sim_spatial_run import env6

def run(root):
    dest=root/'light'
    dest.mkdir(exist_ok=True)
    for f in (root.parent/'accel65/surface').iterdir():
        if f.name in ('geo.npz','capture.json') or (f.name.startswith('f') and f.name[1:-4].isdigit()) or f.name.startswith('shared-'):
            if not (dest/f.name).exists():(dest/f.name).symlink_to(f.resolve())
    env=s.environment(5)
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    env['SIM_TWIN_TASK']='put_object_cabinet'
    ge=env6()
    ge.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g5.json')['device_view']['uuid'])
    for stage,py,en in [('render',sys.executable,ge),('predict',s.setting('--pi05-python'),env)]:
        s.bound([py,'-Bu',HERE/'sim_lit66.py',stage,dest,'--colour'],en,s.B/'rpent',dest/(stage+'.log'),480,5)

if __name__=='__main__':run(Path(sys.argv[1]))
