"""Test bottle colour and contact shadows independently before the loop.
No non-reset RGB input from the native head. Only robot/object poses are refreshed.
"""
from sim_ground64 import grow,cv2,np
from sim_axial64 import paint

def versions(m,rgb,pp):
    masks=m.masks(pp)
    table=(np.maximum.reduce(masks)==0)&(m.board>0)
    robot=np.maximum.reduce([masks[n] for n,p in enumerate(m.prim) if '/robot' in p])
    coloured=rgb.copy()
    attenuation=np.ones(table.shape,np.float32)
    for j in m.bottles:
        if not .74<=pp[j,2]<=.90 or np.linalg.norm(pp[j,:3]-m.pose[j,:3])<.02:continue
        region=masks[j] & (1-robot)
        if not cv2.erode(region,np.ones((7,7),np.uint8)).any():continue
        coloured=paint(m,j,pp,region,coloured)
        if pp[j,2]>.818:continue
        u=region.astype('f')
        shifted=cv2.warpAffine(u,np.float32([[1,0,1],[0,1,4]]),(table.shape[1],table.shape[0]))
        soft=.55*cv2.GaussianBlur(shifted,(25,25),5)+.3*cv2.GaussianBlur(u,(11,11),2)
        attenuation*=1-soft*table
    def under(img):
        return np.rint(img*attenuation[:,:,None]).clip(0,255).astype(np.uint8)
    return dict(shadow=rgb,texture=coloured,contact=under(rgb),both=under(coloured))
