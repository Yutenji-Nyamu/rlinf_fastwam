"""Measure visible geometry on the original proposals. No model, rollout or outcome enters the measurements."""
from pathlib import Path
import numpy as np, json, os, time, sys
M=Path(__file__).resolve().parent
O=M/'round177'
CAL={"rail_z":0.8668962255343622,"offset":[0.0006007321150259242,0.08205589533200092,-0.10991778648143491],"handle_from_target":[0.0034998019883662693,-0.08387969478822777,0.11765917038776741]}
ARM={"axes":[[0,8.940695650494581e-8,0.999999999999996],[-0.9998000063149438,-0.0199986842719307,-1.7229464202488672e-7],[0.9999917089662452,0.004072093380445072,0.000007366761521094936],[0.9999917096532713,0.004071924813857617,0.00000728270966424266],[0.000007152557372795277,-0.000004380941390837108,-0.9999999999648241],[-0.019997954258351085,0.999800020905306,-0.0000048198466818450765]],"anchors":[[-0.29699987173080444,-0.4195000231266022,0.8400002717971802],[-0.29810166358947754,-0.39450401067733765,0.8820002675056458],[-0.29727673530578613,-0.6585004329681396,0.882000207901001],[-0.29852890968322754,-0.4125032126903534,0.941999077796936],[-0.2973054051399231,-0.34474727511405945,1.027498722076416],[-0.2979237139225006,-0.31380388140678406,0.9419986009597778]],"tip":[[-0.01999801870274398,-0.9998000195086473,-0.00001544259782579337,-0.3003234757280238],[0.9998000196162903,-0.019998018774586956,0.000004511927645906911,-0.1938278794829461],[-0.0000048198467096479446,-0.000015349279995706415,0.9999999998705846,0.9419980225781791],[0,0,0,1]],"q0":[-3.016615224282759e-8,-5.666987590302597e-7,-0.000004835828804061748,7.701128623693876e-8,4.63164752773082e-7,-8.158995683515968e-7]}
# Existing project calibrations and pure NumPy primitives from vision107 and render137.
def bar_pixel(head):
    """A light horizontal rail bordered above and below by warmer wood."""
    if head.shape != (240, 320, 3):
        raise ValueError("Expected native 320 x 240 head RGB")
    patch = head[46:173, 63:254]
    warm = patch[:, :, 0].astype(np.float32) - patch[:, :, 2]
    line = np.maximum(0., np.minimum(warm[:-8], warm[8:]) - warm[4:-4] - 15.)
    line[:12] = line[114:] = 0
    score = line.sum(1)
    row = int(np.argmax(score))
    if score[row] < 1500:
        raise ValueError("No visible lower drawer rail")
    band = line[row - 2:row + 3]
    v = np.dot(np.arange(5) + row - 2, band.sum(1)) / band.sum()
    u = np.dot(np.arange(band.shape[1]), band.sum(0)) / band.sum()
    return np.array([63.5 + u, 50.5 + v])


def on_plane(pixel, camera, z):
    intr = np.asarray(camera["intrinsic_K"])
    ext = np.asarray(camera["extrinsic_cv"])[:3]
    rot = ext[:, :3]
    ray = np.linalg.solve(rot, np.linalg.solve(intr, np.r_[pixel, 1.]))
    eye = np.linalg.solve(rot, -ext[:, 3])
    return eye + ray * ((z - eye[2]) / ray[2])
def fk(params, q):
    # Batched version of planner119.Arm.fk for the position of the TCP.
    a,b = np.asarray(params['anchors']),np.asarray(params['axes'])
    x = np.asarray(params['tip'])[:3,3]
    for i in reversed(range(6)):
        theta=(q[:,i]-params['q0'][i])[:,None]
        v=x-a[i]
        x=a[i]+v*np.cos(theta)+np.cross(b[i],v)*np.sin(theta)+np.sum(v*b[i],axis=-1,keepdims=True)*b[i]*(1-np.cos(theta))
    return x
def rail(rgb,camera):
    try:
        p=bar_pixel(rgb)
        return on_plane(p,camera,CAL['rail_z'])+CAL['offset']
    except ValueError:return np.full(3,np.nan)
def inspect_frames(head,wrists,camera):
    # Fraction of highly saturated pixels in the central field of the wrist cameras.
    a=wrists[:,70:210:3,70:250:3]
    return np.r_[rail(head,camera),(np.ptp(a,axis=3)>55).mean((1,2))]
def collect(h,tag):
    frames=[];q=[];changes=[];groups=0
    for s in json.loads((h/'selected152.json').read_bytes()):
        for f in sorted((h/'rollouts'/s['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            groups+=1
            cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
            first=None;prev=None
            for line in f.read_text().splitlines():
                z=json.loads(line)
                d=z['decision'];t=z['start']
                # Already ordered re-observation, or post-clearance step, stays on the original controller.
                hand=bool(z['attempts'] and z['attempts'][0]['mode']=='fresh') or d['route']=='reacquire'
                if hand:continue
                fn=f.parent/f'proposal-{t:04d}.npy'
                with np.load(f.parent/f'input-{t:04d}.npz')as a:
                    if z['outcome']=='regenerated':assert fn.exists()
                    plan=np.load(fn) if fn.exists() else a['actions']
                    x=np.vstack([a['state'],plan])
                    obs=inspect_frames(a['head'],a['wrists'],cam)
                    if t==0:first=obs[:3]
                assert first is not None and x.shape==(51,14)
                q.append(x);frames.append(np.r_[first,obs])
                changes.append([int(z['seed']),t,int(s['label'].split('-')[4]),int(s['channel']),d['route'],d.get('reason',''),z['outcome'],z['stop'],d.get('cpu_s',0),int(bool(z.get('lift_check')))])
        print(tag,groups,len(changes),flush=True)
    assert groups==3648
    q=np.asarray(q)
    left=np.concatenate([fk(ARM,z[:,:,:6].reshape(-1,6)).reshape(-1,51,3) for z in np.array_split(q,40)])
    np.savez(O/f'{tag}.npz',q=q,left=left,obs=frames,z=np.asarray(changes,dtype=str))
    print('done',tag,groups,len(q),flush=True)
if __name__=='__main__':
    os.nice(14)
    for root,tag in [('handoff170/style-selection159','panel'),('style-selection152/extension154','prior')]:
        if not (O/(tag+'.npz')).is_file():collect(M.parent/root,tag)
