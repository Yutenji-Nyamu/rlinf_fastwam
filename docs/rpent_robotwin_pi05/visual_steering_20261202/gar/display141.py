"""Render the current physical scene in a warmed copy of the same layout."""
def parts(task):
    bodies = task.scene.render_system.render_bodies
    return sorted(bodies, key=lambda x:x.entity.per_scene_id)

def paint(task, display, times):
    import numpy as np
    assert not task.crazy_random_light
    def wrist(t):
        return t.robot.left_camera.get_pose(), t.robot.right_camera.get_pose()
    display.cameras.update_wrist_camera(*wrist(task))
    display.scene.update_render()
    task.scene.update_render()
    src, dst = parts(task), parts(display)
    assert len(src)==len(dst)
    changes=0
    for current, retained in zip(src, dst):
        assert current.entity.name==retained.entity.name
        a, b = current._internal_node, retained._internal_node
        if a is None and b is None: continue
        if not np.array_equal(a.position,b.position) or not np.array_equal(a.rotation,b.rotation):
            changes+=1
            b.set_position(a.position)
            b.set_rotation(a.rotation)
    times['moved_nodes']=changes
    times['nodes']=len(src)
