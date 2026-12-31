"""Current-user sign-in entry. Start just the existing 187 reviewer and stop with its queue."""
from pathlib import Path
import os,subprocess,sys,time,shutil,msvcrt
root=Path(__file__).resolve().parents[5]
relay=Path(__file__).resolve().parents[1]/'x185/astra187/relay187.py'
folder=root/'exports/visual-steering-1202/private/astra187'
def active():
    command="Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {$_.CommandLine -like '*\\astra187\\relay187.py*standby*'} | Select-Object -ExpandProperty ProcessId"
    return subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],
        text=True,creationflags=subprocess.CREATE_NO_WINDOW).split()
def main():
    home=Path(sys.argv[1])
    assert (home/'memories').is_dir() and folder.is_dir() and relay.is_file()
    with (folder/'sign-in.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (folder/'v2/stop-pi').exists():return
        ids=active()
        # The native baseline may have its own unfinished work after GAR exits.
        app=Path(os.environ['LOCALAPPDATA'])/'OpenAI/Codex/bin'
        binary=max(app.glob('*/codex.exe'),key=lambda f:f.stat().st_mtime)
        env=dict(os.environ,CODEX_HOME=str(home),GAR187_EXCHANGE='round10pi',GAR187_REVIEWS='8',
                 PATH=str(binary.parent)+os.pathsep+os.environ['PATH'])
        exe=Path(sys.executable).with_name('python.exe')
        assert exe.exists() and shutil.which('codex.exe',path=env['PATH'])
        if sys.argv[2:]==['check']:print('standby entry available');return
        with (folder/'native188.log').open('ab') as stream:
            subprocess.Popen([str(exe),'-X','utf8','-Bu',str(Path(__file__).with_name('purepc188.py')),'standby'],cwd=root,env=env,
                creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
        if ids:return
        log=folder/'sign-in.log'
        with log.open('ab') as stream:
            for delay in (0,30,90,180,300):
                if delay:time.sleep(delay)
                if active() or (folder/'v2/stop-pi').exists():return
                child=subprocess.Popen([str(exe),'-X','utf8','-Bu',str(relay),'standby'],cwd=root,env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
                (folder/'isolated10.pid').write_text(str(child.pid))
                if child.wait()==0:return
if __name__=='__main__':main()
