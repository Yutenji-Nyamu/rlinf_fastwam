"""Counterfactual three-camera replacement on 13 fixed-B16 drawer scenes.

The reference only reads original policy inputs at their archived states. After
the common reset, closed synthetic streams see exclusively current simulator state.
"""
import sys,json,time
from pathlib import Path
import numpy as np
import cv2

from sim_loop86 import SEEDS,TAG,TASK,reference,server,decode,noise
from sim_live79 import ROOT,JOBS,setting
from sim_image79 import device
from sim_cpu79 import save


def inputs(seed,call,rgb,state,prompt):
    assert rgb.dtype==np.uint8 and rgb.shape==(3,240,320,3)
    assert state.dtype==np.float32 and state.shape==(14,)
    req=dict(task=TASK,seed=seed,call=call,noise_seed=noise(seed,(call-1)*50))
    return dict(main_images=rgb[:1],wrist_images=rgb[1:][None],states=state[None],
            extra_view_images=None,task_descriptions=[prompt],_collection_request=req)


def error(a,b):
    delta=a.astype('f')-b
    angular=np.rad2deg(delta[:,[0,1,2,3,4,5,7,8,9,10,11,12]])
    grip=delta[:,[6,13]]
    return dict(degrees=float(np.sqrt(np.mean(angular**2))),grip=float(abs(grip).mean()),
        exact=bool(np.array_equal(a,b)),far=int((abs(angular).max(1)>5).sum()))


def task_model():
    paths={Path(json.loads((reference(k)/'initial.json').read_bytes())['checkpoint']).resolve()for k in SEEDS}
    assert len(paths)==1
    path=paths.pop()
    assert path==(JOBS/'prompt-task-256-adamw/checkpoints/global_step_50000').resolve()
    assert (path/'size_prompt.pt').is_file()and (path/'size_policy.json').is_file()
    return path


def reference_data():
    data={}
    for k in SEEDS:
        folder=reference(k)
        lines=decode(folder)
        assert all(row['instruction']==lines[0]['instruction']and row['start']==50*i and row['noise_seed']==noise(k,i*50)for i,row in enumerate(lines))
        with np.load(ROOT/f'loop86/{k}.npz')as f:
            captured=dict(f)
        for j,line in enumerate(lines):
            with np.load(folder/f'input-{j*50:04d}.npz')as f:
                views=np.concatenate((f['model_head'][None],f['wrists']))
                assert np.array_equal(f['state'],captured['state'][j])
                data[k,j]=dict(rgb=views,state=f['state'],action=f['actions'],label=line['instruction'],
                    body=captured['body'][j],eye=captured['eye'][j])
    return data


def pairs(dest,camera,service,data):
    samples=[]
    logs=[]
    for (k,j),row in data.items():
        if j==0:
            camera.reset(k,row['body'],row['eye'],row['rgb'])
            continue
        frames={mode:camera.render(k,row['body'],row['eye'],mode)for mode in ['baked','dynamic']}
        native=row['rgb']
        full,cost=frames['dynamic']
        baked=frames['baked'][0]
        scenes={'native':native,'baked':baked,'dynamic':full,
                'head':np.concatenate((full[:1],native[1:])),'wrists':np.concatenate((native[:1],full[1:]))}
        samples.append((k,j,row,scenes))
        logs.append(dict(seed=k,step=j*50,cost=cost,mae=np.abs(full.astype('f')-native).mean((1,2,3)).tolist()))
        if k in (53,658,929,940) and j in (1,2,3,4,5,6,9,12):
            tile=np.vstack([np.hstack([img[v]for img in (native,baked,full)])for v in range(3)])
            cv2.imwrite(str(dest/f'views-{k}-{50*j}.png'),tile[:,:,::-1])
    for i in range(0,len(samples),16):
        jobs=samples[i:i+16]
        for name in jobs[0][-1]:
            batch=[inputs(k,j+1,views[name],row['state'],row['label'])for k,j,row,views in jobs]
            if service is None:continue
            values=service._predict_group(batch)
            for index,(y,(k,j,row,_))in enumerate(zip(values,jobs)):
                logs[i+index][name]=error(y['action'],row['action'])
        save(dest/'pairs.json',logs)
    return logs


def rollout(dest,kind,send,camera,service,data):
    control=kind=='native'
    start=time.perf_counter()
    rows=send({k:kind for k in SEEDS})
    warm=time.perf_counter()
    end={}
    packets=[]
    times=[]
    saved={}
    while rows:
        moves={}
        tick=time.perf_counter()
        active,requests=[],[]
        for k,row in rows.items():
            if row['done']:
                end[k]=row
                continue
            j=row['step']//50
            assert row['step']==50*j and row['digest']==camera.digest
            info=dict(seed=k,step=row['step'])
            if not j or control:
                expected=data[k,j]
                for key in ('state','body','eye'):assert np.array_equal(row[key],expected[key]),(k,j,key)
                image=expected['rgb']
            else:
                image,metrics=camera.render(k,row['body'],row['eye'],kind)
                info.update(metrics)
            active.append(k)
            saved[f'{k}-{j}-rgb']=image
            saved[f'{k}-{j}-state']=row['state']
            requests.append(inputs(k,j+1,image,row['state'],data[k,0]['label']))
            packets.append(info)
        if not requests:break
        ready=time.perf_counter()
        values=service._predict_group(requests)
        predicted=time.perf_counter()
        for k,r in zip(active,values):
            j=rows[k]['step']//50
            x=r['action']
            if control or not j:assert np.array_equal(x,data[k,j]['action']),(k,j,error(x,data[k,j]['action']))
            moves[k]=x
            saved[f'{k}-{j}-action']=x
        rows=send(moves)
        times.append(dict(active=len(moves),render=ready-tick,policy=predicted-ready,physics=time.perf_counter()-predicted))
    done=time.perf_counter()
    assert len(end)==len(SEEDS)
    if control:
        expected=json.loads((ROOT/'loop86/report.json').read_bytes())['0']['end']
        assert end=={k:expected[str(k)]for k in SEEDS}
    log=dict(kind=kind,cases=end,reset=warm-start,h50=times,requests=packets,elapsed=done-start)
    print(kind,sum(r['won']for r in end.values()),len(packets),round(log['elapsed'],2),flush=True)
    save(dest/f'{kind}.json',log)
    np.savez(dest/f'{kind}.npz',**saved)


def main(path,mode):
    from sim_bake86 import Camera
    path.mkdir()
    material=reference_data()
    if mode=='cpu':
        cam=Camera(False)
        pairs(path,cam,None,material)
        print('CPU replay and all paired inputs built',flush=True)
        return
    import torch
    import cabinet_policy73
    print('GPU',device(),flush=True)
    s=time.perf_counter()
    service=cabinet_policy73.policy(False)(task_model(),Path(setting('--pi05-rlinf-repo')),0,16,15,path/'batches.jsonl')
    try:
        cam=Camera(True)
        print('Camera build',cam.build,'model and camera',time.perf_counter()-s,flush=True)
        logs=pairs(path,cam,service,material)
        print('identical native results',sum(r['native']['exact']for r in logs),'/',len(logs),flush=True)
        with server(path)as send:
            for kind in ['native','dynamic','baked']:
                rollout(path,kind,send,cam,service,material)
        save(path/'done.json',dict(peak_gib=torch.cuda.max_memory_allocated()/2**30,elapsed=time.perf_counter()-s))
    finally:service.close()


if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
