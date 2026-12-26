"""Coalesce only the two identical availability probes made by SAPIEN on import.

One import group per process wave and device visibility. First caller runs the
real system check. Command failures and all resource or device queries pass through.
"""
from pathlib import Path
from unittest.mock import patch
import fcntl,os,sys,time,shutil,json,hashlib
COMMAND="nvidia-smi > /dev/null 2>&1"
def init_sapien(folder=None):
    if folder is not None:
        os.environ['GAR182_SETUP']=str(folder.resolve())
    name=os.getenv('GAR182_SETUP')
    if not name or 'sapien' in sys.modules:return
    command=shutil.which('nvidia-smi')
    if not command:return
    group=Path(name)
    binary=Path(command).stat()
    visibility=[os.getenv(k,'')for k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','LD_PRELOAD')]
    label=hashlib.sha256(repr((command,binary.st_ino,binary.st_mtime_ns,visibility)).encode()).hexdigest()[:16]
    marker=group/f'check-{label}.json'
    native=os.system
    def probe(cmd):
        call=sys._getframe(1)
        if cmd!=COMMAND or call.f_globals.get('__name__')!='sapien._vulkan_tricks':
            return native(cmd)
        with marker.open('a+')as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.seek(0)
            try:last=json.load(f)
            except ValueError:last={}
            if last.get('exit')==0 and 0<=time.time()-last['at']<300:
                return last['exit']
            t=time.time()
            code=native(cmd)
            f.seek(0);f.truncate()
            json.dump(dict(at=time.time(),seconds=time.time()-t,exit=code,scope=visibility[0]),f)
            return code
    with patch.object(os,'system',probe):
        import sapien
