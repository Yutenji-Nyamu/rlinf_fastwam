"""CPU only. Test protocol wiring with a hold-motion fixture, never produce policy results."""
import os, sys, tempfile
from pathlib import Path

def fixture():
    import numpy as np
    import evalworker as e
    from sim_cpu79 import prepare_physics
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
    prepare_physics()
    e.init()
    def read_camera(task, display, capture):
        return {k:dict(intrinsic_cv=np.eye(3),extrinsic_cv=np.eye(4)) for k in e.CAM}, np.zeros((3,240,320,3),np.uint8)
    e.camera_frame=read_camera
    class Hold:
        def predict(self,packet):
            u=np.repeat(packet['ee'][None],160,axis=0)
            return dict(action=u,x20=np.zeros((160,20),np.float32),request=packet['_collection_request'],
                        batch_id=1,batch_size=1)
    def planner(robot,side):
        def request(target,last_qpos=None):
            q=last_qpos if last_qpos is not None else getattr(robot,side+'_entity').get_qpos()
            assert target.shape==(7,) and len(q)>=6
            return dict(status='Success',position=q[:6][None].copy(),velocity=np.zeros((1,6)))
        return request
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as tmp:
        for t,name in enumerate(e.tasks):
            bank=e.read(e.D/'tasks'/name/'bank.json')
            seed=bank['seeds'][0]
            row=bank['by_seed'][str(seed)]
            for mode in ('reactive','autonomous'):
                os.environ['SIM_TWIN_TASK']=name
                ep=e.make(t,seed,row['episode_info'])
                ep.limit=8;ep.step=0;ep.params=row['episode_info'];ep.seed=seed
                robot=ep.task.robot
                for side in ('left','right'):
                    setattr(robot,side+'_plan_path',planner(robot,side))
                path=Path(tmp)/str(t)/mode
                e.execute(ep,5,True if t else None,ep.task,path,row,bank,e.Tracer(Hold()),0.,dict(revision='fixture',out=mode))
                receipt=e.read(path/'result.json')
                assert receipt['steps']==8 and receipt['space']=='ee' and receipt['reactive']==(mode=='reactive')
                with np.load(path/'tape.npz')as tape:
                    assert tape['raw'].shape==(1,160,16) and tape['outputs20'].shape==(1,160,20)
                if not t and mode=='reactive':assert len(ep.task._ee185)>0
                print('fixture',t,mode,'PASS',flush=True)
                e.close(ep)
    from reactive142 import shutdown
    shutdown()
    os._exit(0)

def check():
    from eval185 import w,D,X,A,E,G,M,R,B,stage
    from cabinet_collect113 import cpu_env
    import subprocess
    stage()
    cfg=cpu_env()
    cfg['PYTHONPATH']=os.pathsep.join(map(str,(D,X,A,E,G/'native141',M,R,M/'multi181',
        B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar',cfg['PYTHONPATH'])))
    subprocess.run([w.AP,'-Bu',Path(__file__).resolve(),'fixture'],cwd=B/'rpent',env=cfg,check=True)

if __name__=='__main__':
    if sys.argv[1:]==['fixture']:fixture()
    else:check()
