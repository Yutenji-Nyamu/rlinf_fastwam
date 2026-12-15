from pathlib import Path
import sys,json,zipfile,io
import numpy as np
from PIL import Image

def export(home):
    draw=home/"rt"
    dojo=home/"shadow/DE/spatial/worker"
    with zipfile.ZipFile(home/"visuals.zip","w")as z:
        for name,folder,which,opts in [
            ('dojo',dojo,'spatial-lod',['native','repeat','leftdetail','fixed','uv','leftuv','wide','guard','lefttint','tint']),
            ('cabinet',draw,'compact',['native','repeat','raw','paint','warp','clean','service']),
            ('colour',home/'colour','compact',['paint','warp','clean']),
            ('fine',draw,'fine',['native','raw','clean','warp'])]:
            if not (folder/(which+'.npz')).is_file():continue
            source=np.load(folder/(which+'.npz'))
            for key in opts:
                for cam in ["head","left","right"]:
                    if cam+"_"+key not in source.files:continue
                    for i,a in enumerate(source[cam+"_"+key]):
                        if i==0:continue
                        buf=io.BytesIO()
                        Image.fromarray(a).save(buf,"JPEG",quality=94,subsampling=0)
                        z.writestr(f"{name}/{cam}/{key}/{i*50}.jpg",buf.getvalue())
    print('previews bytes',(home/'visuals.zip').stat().st_size)
if __name__=='__main__':export(Path(sys.argv[1]))
