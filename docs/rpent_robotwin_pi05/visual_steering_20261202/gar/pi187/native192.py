"""Resume missing seeds. Keep the initial launch order and completed judgments untouched."""
import native191 as base
import sys
def verified():
    gate=base.D.parent/'prompt192/toolcheck/validated.json'
    return gate.is_file() and base.n.read(gate)['strict']==[True,True]
def run(tail=False):
    D=base.D
    sys.path.append(str(base.n.W.parent/'work187'))
    import astra193 as astra
    fast=verified()
    release=astra.pinned(astra.NATIVE) if fast else dict(version=astra.LEGACY)
    save=base.n.save
    index=D/'capture-version.json'
    def stamp(old,order):
        if fast and not index.exists():
            save(index,dict(previous=astra.LEGACY,completed_before=old,
                            release=release,remaining_at_switch=order))
    def save_next(path,row):
        if path.name=='order191.json':
            path=D/'order150.json'
            row=dict(row,executor=release['version'])
            stamp(row['old'],row['order'])
        if path.name=='done.json' and index.exists():
            row=dict(row,capture_index=index.name)
        save(path,row)
    base.n.save=save_next
    original=base.n.make
    if fast:
        from frames192 import enable
        def instrument(cfg,gpu,live):
            cmd=original(cfg,gpu,live)
            return enable(cmd,cfg['limit']) if live else cmd
        base.n.make=instrument
        print('validated toolkit boundary capture enabled',flush=True)
    try:
        if tail:
            # If the reviewer was offline at 150k, keep the original blocking queue at the end.
            bank=base.outline()
            old=[[x['t'],x['s']]for x in bank if base.file(x).is_file()]
            stamp(old,[[x['t'],x['s']]for x in bank if [x['t'],x['s']]not in old])
            base.n.run()
        else:base.run()
    finally:base.n.save=save;base.n.make=original
if __name__=='__main__':
    assert len(base.outline())==240
    if sys.argv[1] in ('run','tail'):run(sys.argv[1]=='tail')
    else:print('pending',sum(not base.file(x).is_file()for x in base.outline()),'boundary',verified())
