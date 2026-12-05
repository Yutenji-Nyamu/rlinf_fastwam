import json
from types import SimpleNamespace
import numpy as np
from robots.robotwin.scene_points import capture_scene_points


def test_functional_point_follows_current_actor_pose():
    position=np.array([.1,.2,.3])
    local=np.eye(4,dtype=int);local[0,3]=2
    def transform():
        t=np.eye(4);t[:3,3]=position;return t
    actor=SimpleNamespace(config={'functional_matrix':[np.eye(4,dtype=int).tolist()],
       'target_pose':[local.tolist()],'scale':[.5,.5,.5]},
       get_pose=lambda:SimpleNamespace(p=position,q=[1.,0.,0.,0.],to_transformation_matrix=transform),
       get_point=lambda *args:None)
    task=SimpleNamespace(box=actor,duplicate=[actor],ordinary_config={})
    before=capture_scene_points(task)
    position[:]=[.4,.5,.6]
    after=capture_scene_points(task)
    a=json.loads(before.tobytes());b=json.loads(after.tobytes())
    assert list(a)==['box']
    assert a['box']['points']['functional:0'][:3]==[.1,.2,.3]
    assert b['box']['points']['functional:0'][:3]==[.4,.5,.6]
    assert a['box']['points']['target:0']==[1.1,.2,.3]
    assert before.dtype==np.uint8
