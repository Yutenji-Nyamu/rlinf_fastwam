"""A result completed out of order is claimed at the original slot, never simulated twice."""
from pathlib import Path
import sys,os,runpy,json,fcntl
def main():
    key=sys.argv[1];folder=Path(sys.argv[2]).parent
    if folder.name!='v2':runpy.run_path(str(Path(__file__).with_name('legacy187.py')),run_name='__main__');return
    extra=os.environ.get('ASTRA187_LEDGER')=='ahead187'
    dest=folder/'live'/key
    early=folder/'ahead187'/key
    gate=folder/'gates187';gate.mkdir(exist_ok=True)
    with (gate/key).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/'result.json').exists():return
        if extra and dest.exists():return
        if (early/'result.json').exists():
            r=json.loads((early/'result.json').read_bytes())
            assert r.get('protocol')=='onepass187' and key==f"{r['t']}-{r['seed']}-{r['policy']}"
            if not extra:early.rename(dest)
            return
        runpy.run_path(str(Path(__file__).with_name('onepass187.py')),run_name='__main__')
if __name__=='__main__':main()
