"""Hand off the same two devices after the final camera process releases them."""
from switch155 import M,G,W,read,write,Path
import hashlib,os
def active(root=M):
    marker=root/'collect155.py.pid'
    if not marker.exists():return False
    value=marker.read_text().strip()
    if not value.isdigit():return False
    proc=Path('/proc')/value
    try:
        return proc.stat().st_uid==os.getuid() and os.fsencode(root/'collect155.py') in (proc/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,ProcessLookupError):return False
if __name__=='__main__':
    import tempfile
    with tempfile.TemporaryDirectory()as tmp:
        test=Path(tmp)
        assert not active(test)
        (test/'collect155.py.pid').write_text(str(os.getpid()))
        assert not active(test)
    src=M/'extension154.py';backup=W/'extension154.before155'
    if not backup.exists():write(backup,src.read_text())
    old=backup.read_text()
    guard='        while min(free_mib(10))<61000:time.sleep(3)'
    assert old.count(guard)==1
    new=old.replace(guard,"""        from release155 import active
        while active():time.sleep(2)
"""+guard)
    compile(new,src.name,'exec')
    assert src.read_text()in (old,new)
    if active()and not (G/'handoff154/started.json').exists():
        write(src,new)
        assert src.read_text()==new
        write(W/'release.json',dict(source=hashlib.sha256(src.read_bytes()).hexdigest(),previous=hashlib.sha256(old.encode()).hexdigest()))
    print('collecting',active(),'gate present',src.read_text()==new)
