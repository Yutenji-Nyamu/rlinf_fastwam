"""Project the as-proposed arm path into the actual head view at observation time."""
from offline178 import *
from observations177 import bar_pixel
import base64,cv2
def encode(rgb):
    return base64.b64encode(cv2.imencode('.jpg',rgb[:,:,::-1],[1,92])[1]).decode('ascii')
def project(points,cam):
    uv=np.c_[points,np.ones(len(points))]@np.array(cam['extrinsic_cv'])[:3].T@np.array(cam['intrinsic_K']).T
    return (uv[:,:2]/uv[:,2:3]).round(3).tolist()
def sample():
    q,l,xy,o,w,mass,z=read_batch('panel')
    selected=check(q,l,xy,o,w,mass,z[:,9]=='1')
    h=M.parent/SOURCES[0][1]
    items=[]
    for channel in [5,13,15]:
        i,=np.flatnonzero((z[:,0]=='70')&(z[:,1]=='150')&(z[:,2]=='93000')&(z[:,3]==str(channel)))
        s,=[r for r in json.loads((h/'selected152.json').read_bytes()) if r['label'].split('-')[4]=='93000' and r['channel']==channel]
        f=h/'rollouts'/s['label']/'formal/A/seed-70'
        cam=json.loads((f/'initial.json').read_bytes())['camera']
        with np.load(f/'input-0150.npz')as a:head=a['head'];wrist=a['wrists'][0]
        tip=l[i]
        items.append(dict(channel=channel,head=encode(head),wrist=encode(wrist),tip=project(tip,cam),
                 anchor=project([np.r_[xy[i],.741]],cam)[0],rail=bar_pixel(head).round(1).tolist(),
                 motion=((tip-tip[0])*1000).round(3).tolist(),speed=(norms(np.diff(tip,axis=0))*1000).round(3).tolist(),
                 peak_drop=round(float((np.maximum.accumulate(tip[:,2])-tip[:,2]).max()*1000),1),
                 dist=round(float(norms(tip[:,:2]-xy[i]).max()*1000),1),
                 travel=round(float((o[i,1]-o[i,4])*1000),1),stop=z[i,7],why=z[i,5],direct=bool(selected[i])))
    return items
if __name__=='__main__':print(json.dumps(sample(),separators=(',',':')))
