"""Build the deferred X186 comparison from inspected active-scene receipts. Never run an evaluator here."""
from suite187 import *
def audit_x():
    rows=styles.X
    assessments={}
    keys=[]
    for t,sub in enumerate(mid.PANEL):
        for s in sub['seeds']:
            k=f'{t}-{s}-x'
            for name in ('autonomous','reactive'):
                row=w.read(rows.parent/name/str(t)/'5'/str(s)/'result.json')
                assert row['checkpoint']==styles.expected['x'] and row['complete'] and row['seed']==s
                assert row['channel']==5 and row['task']==sub['task'] and bool(row['reactive'])==(name=='reactive')
                if name=='autonomous':base=row
                else:assert (base['scenes'],base['text'])==(row['scenes'],row['text'])
                scores=assessments.setdefault(name,[0]*5)
                scores[t]+=int(row['success'])
            assert (A/'packets'/k/'manifest.json').exists()
            keys.append(k)
    past,_=select('x')
    assert len(set(keys))==240 and set(past)<=set(keys)
    info=styles.audit()['x']
    daily=w.read(M/'xlong186/follow187/daily48_results.json')
    bank=w.read(R/'daily48.json')
    assert bank['digest']==daily['selection_digest'] and 'X186-50k'in daily['models']
    return dict(status='hold',step=50000,model=styles.expected['x'],after='pi182-budget10',protocol='budget10',
        caps=[3,10],controller='native_ee',previous_separate=len(past),fresh=keys,same_panel=assessments,
        style_present=192-info['missing'],style_missing=info['jobs'],follow_selection=daily['selection_digest'],
        pairs=len(bank['selected']),fast64=False)
if __name__=='__main__':
    z=audit_x()
    print(json.dumps(z))
