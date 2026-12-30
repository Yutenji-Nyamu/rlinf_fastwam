"""Replay only named branches in the dedicated CPU environment."""
from phys187 import here,one
import sys
if __name__=='__main__':
    for k in sys.argv[1:]:
        assert k.endswith('-pi')and len(k.split('-'))==3 and all(x.isdecimal() for x in k.split('-')[:2])
        one(here/'reviews'/(k+'.json'))
