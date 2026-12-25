"""Apply frozen rules to prior 44/45/50k proposals. Never execute a model or a simulator."""
from observations177 import M,O,collect
from wrist177 import check
import os
os.nice(14)
if not (O/'early.npz').is_file():collect(M.parent/'style-selection152','early')
if not (O/'early_patch.npy').is_file():check('early',M.parent/'style-selection152')
