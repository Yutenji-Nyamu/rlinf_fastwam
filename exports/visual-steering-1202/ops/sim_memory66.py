"""Sample whole-device used memory on the two dedicated cards, including graphics."""
import time,sys,json
from pathlib import Path
import pynvml as nv
def monitor(root):
    nv.nvmlInit()
    try:
        cards=[nv.nvmlDeviceGetHandleByIndex(i) for i in [5,6]]
        begin=time.time()
        with (root/'reservation.jsonl').open('x') as f:
            while time.time()-begin<3900 and not (root/'resumed-66.json').exists():
                values=[round(nv.nvmlDeviceGetMemoryInfo(c).used/2**20)for c in cards]
                f.write(json.dumps([round(time.time(),2),*values])+'\n')
                f.flush()
                time.sleep(.75)
    finally:
        nv.nvmlShutdown()
if __name__=='__main__':monitor(Path(sys.argv[1]))
