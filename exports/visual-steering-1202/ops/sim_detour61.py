from pathlib import Path
import sys
root=Path(sys.argv[1])
base=root.parents[2]
sys.path.extend([str(base/k)for k in ['ops','inference','data']])
from cabinet_recenter_teacher import batch,CANDIDATES
batch({k:dict(yaw=True,detour=True,hover=.096) for k in CANDIDATES})
