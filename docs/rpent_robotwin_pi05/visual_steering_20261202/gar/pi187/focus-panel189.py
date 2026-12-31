from pathlib import Path
import json
W=Path(__file__).resolve().parent;H=W.parents[1]/'handoff182'
P=W/'early'
def choose():
    def load(p):return json.loads(p.read_bytes())
    native=[(0,53),(1,70),(1,74),(2,41),(2,52),(3,22),(4,138),(4,490)]
    # Additional former rescues cover cases where cautious behavior can miss a necessary edit.
    tests=native+[(0,1842),(2,12),(4,97)]
    # First clean unchanged control of each task in the historical panel.
    controls=[(0,1619),(1,194),(2,210),(3,151),(4,258)]
    rows={(row[0],row[1]):row for row in load(H/'pi187/mid50/paired-report.json')['rows']}
    assert all(all(rows[k][2:5])for k in controls)
    assert all((H/f'pi187/pure188/{t}-{s}/result.json').exists()for t,s in native)
    keys=[f'{t}-{s}-pi'for t,s in tests+controls]
    assert len(set(keys))==16
    return keys
if __name__=='__main__':
    assert json.loads((P/'status.json').read_bytes())['label']=='matrix'
    x=choose()
    (P/'adjust-cases.json').write_text(json.dumps(x))
    (P/'adjust.ready').touch()
    print('armed',len(x))
