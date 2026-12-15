"""Retry the paired trial with one geometry manifest per unique layout."""
from sim_finish61 import paired,Path,sys,time,s
root=Path(sys.argv[1])
for j in range(150):
    if (root/'src/sim_layout61.py').is_file():break
    time.sleep(1)
if (root/'src/sim_layout61.py').is_file():
    paired(root,'policy2')
