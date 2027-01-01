"""Resume missing seeds. Keep the initial launch order and completed judgments untouched."""
import native191 as base
import sys
def verified():
    gate=base.D.parent/'prompt192/toolcheck/validated.json'
    return gate.is_file() and base.n.read(gate)['strict']==[True,True]
def run():
    D=base.D
    save=base.n.save
    def save_next(path,row):
        if path.name=='order191.json':path=D/'order150.json'
        save(path,row)
    base.n.save=save_next
    original=base.n.make
    if verified():
        from frames192 import enable
        def instrument(cfg,gpu,live):
            cmd=original(cfg,gpu,live)
            return enable(cmd,cfg['limit']) if live else cmd
        base.n.make=instrument
        print('validated toolkit boundary capture enabled',flush=True)
    try:base.run()
    finally:base.n.save=save;base.n.make=original
if __name__=='__main__':
    assert len(base.outline())==240
    if sys.argv[1]=='run':run()
    else:print('pending',sum(not base.file(x).is_file()for x in base.outline()),'boundary',verified())
