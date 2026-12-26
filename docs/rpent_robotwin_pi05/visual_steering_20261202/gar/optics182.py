"""Paired 3-camera measurements on identical live physical states. Diagnostic only."""
from record182 import *
def run():
    from size_solver_cache import enable
    enable()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('5','6')
    path=A/'optics';path.mkdir(exist_ok=True)
    r=next(r for r in read(A/'query2.json')['items'] if r['key']=='4-00-fast-+1.00')
    dest=A/'frames'/r['key']
    prev=Pixels(dest)
    z=dict(np.load(trajectory(r)))
    begin=time.monotonic()
    ep=make(4,r['seed'],read(root(4,0)/'meta.json')['params'],True)
    task=ep.task
    cam=task.cameras
    sensors=[*cam.static_camera_list,cam.left_camera,cam.right_camera]
    assert len(sensors)==3
    print('warmup',time.monotonic()-begin,flush=True)
    rows=[];imgs=[];act=0
    for k in range(len(z['act'])):
        q,w=world(ep)
        assert np.array_equal(q,z['q'][k])and np.array_equal(w,z['w'][k])
        if k in [0,1,10,18,29,35,39,44,50,56,62,77,91,95,104,113]:
            ref=prev[k]
            pics=[ref]
            for spp in [32,8,4]:
                t0=time.perf_counter()
                for c in sensors:c.set_property('spp',spp)
                task._update_render();t1=time.perf_counter()
                cam.update_picture();t2=time.perf_counter()
                view=cam.get_rgb()
                rgb=np.stack([view[c]['rgb']for c in CAM])
                dt=time.perf_counter()-t0
                delta=np.abs(rgb.astype('f')-ref)
                diff=delta.mean(axis=(1,2,3))
                rows.append(dict(step=k,spp=spp,t=dt,mae=diff.tolist(),draw=t2-t1,move=t1-t0,max=float(delta.max()),p95=float(np.percentile(delta,95))))
                pics.append(rgb)
                print('spp',spp,'at',k,round(dt,4),diff,flush=True)
            imgs.append(np.stack(pics))
            write(path/'rows.json',rows)
        t0=time.monotonic()
        task.take_action(z['act'][k].copy(),action_type='qpos')
        act+=time.monotonic()-t0
    np.save(path/'images.npy',np.stack(imgs))
    print('final',time.monotonic()-begin,act)
    write(path/'done.json',dict(rows=rows,act=act))
if __name__=='__main__':
    try:run();sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
