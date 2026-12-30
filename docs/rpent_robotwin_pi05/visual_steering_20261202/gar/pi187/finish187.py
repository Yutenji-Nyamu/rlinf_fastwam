from pathlib import Path
import os,time,signal,json,sys
ROOT=Path(__file__).resolve().parent
V=ROOT.parents[1]/'handoff182/astra187/v2'
U=V/'serial187'
def load(p):return json.loads(p.read_bytes())
def current(pid,inode,name,parent):
    p=Path('/proc',str(pid));assert p.stat().st_uid==os.getuid()and p.stat().st_ino==inode
    assert (p/'stat').read_text().split()[3]==str(parent)
    cmd=(p/'cmdline').read_bytes().split(b'\0')
    assert os.path.basename(os.fsdecode(cmd[2]))==name
    return p,cmd
def finish(facts):
    a=load(V/'canonical187.json')
    assert len(set(a['ids']))==len(a['ids']) and a['results']['pi']['n']==240
    rows=load(U/'bound8/proof.json');assert len(rows)==8
    assert len(list((V/'spoolpi187').glob('*.query')))>0
    assert all(f.with_suffix('.answer').exists()for f in (V/'spoolpi187').glob('*.query'))
    assert all(not load(d/'status.json')['active']for d in (U/'formal10',U/'bound8'))
    assert not (U/'phase.json').exists()
    for p in facts['parked']:
        assert current(*p)[0].joinpath('stat').read_text().split()[2]=='T'
    for card,values in facts['pi'].items():
        p,cmd=current(*values)
        assert cmd[cmd.index(b'--port')+1]==str(58200+int(card)).encode() and os.fsencode(V.parent/'pi_serve187.py')in cmd
    for values in facts['pi'].values():
        p,cmd=current(*values)
        os.kill(int(p.name),signal.SIGTERM)
    for _ in range(100):
        if all(not (p:=Path('/proc',str(v[0]))).exists()or (p/'stat').read_text().split()[2]=='Z' for v in facts['pi'].values()):break
        time.sleep(.2)
    else:raise RuntimeError('service still exiting, inspect')
    status=dict(at=time.strftime('%F %T %z'),cards=[5,6],policy='both cards one evaluation',state='hold other work per request',
        finished='pi182-180000',counts={k:[r['ok'],r['n']]for k,r in a['results'].items()},budget_pilot=len(rows),
        next='X186 50k paired Astra, remaining seeds only',remainder=[k for k in [str(t['t'])+'-'+str(t['seed'])+'-x'for t in load(V.parent/'bank.json')if t['policy']=='x']if k not in a['ids']])
    assert len(status['remainder'])==240-a['results']['x']['n']
    out=U/'phase.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=1));tmp.replace(out)
    (V/'spoolpi187/done').touch()
    print(status['counts'],len(status['remainder']),status['at'])
if __name__=='__main__':finish(load(Path(sys.argv[1])))
