"""Counterfactual upper bound and held-out tone test on pixels changed by the material pass."""
import json,sys
from pathlib import Path
import numpy as np
import cv2

def prepare(root):
    src=root.parent/'accel70/test'
    dest=root/'test'
    dest.mkdir(exist_ok=True)
    (dest/'capture.json').write_bytes((src/'capture.json').read_bytes())
    data=dict(np.load(src/'compact.npz'))
    summary={}
    for cam in ('head','left','right'):
        native,raw,paint=[data[cam+'_'+k] for k in ('native','raw','paint')]
        mask=(paint!=raw).any(-1)
        oracle=raw.copy()
        oracle[mask]=native[mask]
        calibrated=raw.copy()
        fit=mask.copy()
        fit[3:]=False
        # Calibration uses only t=0,50,100. Do not learn a separate mapping from the later views.
        table=[]
        for color in np.unique(paint[fit],axis=0):
            filtered=mask & (paint==color).all(-1)
            sample=native[filtered&fit]
            if len(sample)<12:continue
            value=np.median(sample,axis=0).astype('uint8')
            calibrated[filtered]=value
            table.append([color.tolist(),value.tolist(),len(sample)])
        rows=[]
        for i,m in enumerate(mask):
            rows.append(dict(t=i*50,n=int(m.sum()),mae=[float(abs(im[i][m].astype('f')-native[i][m]).mean()) if m.any()else None for im in (raw,paint,calibrated)]))
        summary[cam]=dict(rows=rows,table=table[:20])
        data[cam+'_clean']=oracle
        data[cam+'_warp']=calibrated
        if cam=='head':
            cv2.imwrite(str(root/'twin72.png'),np.vstack([np.hstack([value[i]for value in (native,raw,paint,calibrated,oracle)])for i in (3,4,5)])[:,:,::-1])
    (root/'tone.json').write_text(json.dumps(summary))
    np.savez(dest/'compact.npz',**data)

if __name__=='__main__':prepare(Path(sys.argv[1]))
