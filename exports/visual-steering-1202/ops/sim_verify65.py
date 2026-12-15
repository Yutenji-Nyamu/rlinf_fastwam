"""Execute the one outstanding actor comparison after a complete checkpoint."""
import sys
from pathlib import Path
from sim_repeat65 import check_masks
if __name__=='__main__':
    root=Path(sys.argv[1])
    check_masks(root)
    assert (root/'hull-actions.json').is_file()
    print('action comparison finished',flush=True)
