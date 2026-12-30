"""Reuse the validated dual-card 32 SPP camera pipeline unchanged except for the destination."""
from cohort187 import R,M,D
import os,sys
from pathlib import Path
orig=M/'x186/recoverwide_gpu.py'
src=orig.read_text()
assert src.count("D=H/'recoverwide'")==1
if sys.argv[1]=='record':
    assert (D/'qualified.json').is_file()
    assert (D/'candidate').is_dir()
exec(compile(src.replace("D=H/'recoverwide'","D=H/'recover187'"),str(orig),'exec'))
