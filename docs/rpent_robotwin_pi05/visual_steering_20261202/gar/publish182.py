"""Use the existing dataset account for reviewed, immutable GAR 182 episode sets."""
from pathlib import Path
import hashlib,zipfile,json,fcntl,os,time,sys,re,io
if __name__!='__main__' or sys.argv[1:] not in (['--drawer-order182'],['--four182'],['--ready-four182']):raise SystemExit(1)
ready182=sys.argv[1]=='--ready-four182'
four182=ready182 or sys.argv[1]=='--four182'
relative182='gar/182-four' if four182 else 'gar/182-order'
A182=Path(__file__).resolve().parent
M182=A182.parent
dest182=Path(os.environ['GAR_FOUR182_ARCHIVE'if four182 else'GAR_ORDER182_ARCHIVE']).resolve()
def load182(p):return json.loads(p.read_bytes())
if four182:
    record182=load182(dest182/('inventory.json'if ready182 else 'complete182.json'))
    table182=record182['volumes']
    # Only immutable complete groups of the reviewed 1909 branch trajectories can be released.
    pool182=load182(A182/'study.json')['items']
    assert len(pool182)==len(set(x['key']for x in pool182))==1909 and record182['goal']==1909
    assert 0<len(table182) and sum(v['episodes']for v in table182.values())==record182['episodes']
    standard182={}
    for t,tag in enumerate(['handover','basket','two-cans','scanner'],1):
        group=sorted((x for x in pool182 if x['t']==t),key=lambda x:(x['i'],x['key']))
        for k in range(0,len(group),16):
            standard182[f'{tag}-{k//16:02d}.zip']=group[k:k+16]
    allowed182={'metadata.json','rgb.zst','q.npy','execution.npz','views.npy','offsets.npy'}
    assert set(table182)<=set(standard182)
    for nm,rec in table182.items():
        members=standard182[nm]
        assert rec['keys']==[x['key']for x in members] and rec['episodes']==len(members)
        assert rec['steps']==sum(x['n'] for x in members) and rec['file']==nm
        item=dest182/nm
        assert item.resolve().parent==dest182 and item.stat().st_size==rec['nbytes']
        with zipfile.ZipFile(item) as opened:
            names=opened.namelist()
            assert len(names)==len(members)*len(allowed182)
            assert set(names)=={x['key']+'/'+f for x in members for f in allowed182}
            for x in members:
                meta=json.loads(opened.read(x['key']+'/metadata.json'))
                assert meta['verified_stable'] and meta['key']==x['key'] and meta['n']==x['n']
                assert meta['settle_steps']==200 and set(meta['sha256'])==allowed182-{'metadata.json'}
    names182=sorted(table182)
    docs182=[]
    if not ready182:
        assert load182(A182/'sealed.json')['episodes']==1909 and set(table182)==set(standard182)
        assert record182['episodes']==1909 and sum(v['steps']for v in table182.values())==443582
        assert sorted(k for v in table182.values()for k in v['keys'])==sorted(r['key']for r in pool182)
        for nm in ['readfour182.py','four182.md']:
            assert (A182/nm).is_file()
        (dest182/'readfour182.py').write_bytes((A182/'readfour182.py').read_bytes())
        (dest182/'README.md').write_text((A182/'four182.md').read_text().split('## 项目入口')[0].strip()+'\n')
        docs182=['readfour182.py','complete182.json','README.md']
else:
    assert (M182/'round181order/frames/order181_audit.json').exists()
    record182=load182(dest182/'order182.json')
    assert record182['episodes']==78 and record182['starts']==20323 and record182['scenes']==34
    table182=record182['files']
    names182=[f'order182-{i:02}.zip'for i in range(10)]
    assert set(names182)==set(table182)
    docs182=['order182.json','README.md']
for nm in names182+docs182:
    assert (dest182/nm).is_file() and (dest182/nm).resolve().parent==dest182
lock182=(A182/'publish182.lock').open('a+')
# A final pass can be submitted while an immutable subset is still transferring.
# Read the shared receipt only after the first transfer has released it.
if four182 and not ready182:
    print('waiting for exclusive archive writer',flush=True)
    fcntl.flock(lock182,fcntl.LOCK_EX)
    print('final pass',len(names182),len(docs182),flush=True)
else:
    fcntl.flock(lock182,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=(M182/'bank149b.py').read_text()
__file__=str(M182/'ship163b.py')
exec(compile(source[:source.index('store=p.parent/')],'existing-public-drawer','exec'))
assert repo=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
memo=A182/('published-four182.json'if four182 else'published182.json')
read=lambda f:json.loads(f.read_bytes())
receipt=read(memo)if memo.exists()else dict(repo=repo,version=relative182,files={},groups={})
assert receipt['version']==relative182 and receipt['repo']==repo
src=(M182/'bank149b.py').read_text()
exec(compile(src[src.index('def store_file('):src.index('groups=[[]]')].replace('gar/149/',relative182+'/').replace('GAR 149 training','GAR 182 episodes').replace('PUBLIC149','PUBLIC182'),'checked-uploads','exec'))
for member182 in names182+docs182:
    fn182=dest182/member182
    digest182=digest(fn182)
    if member182 in names182:assert digest182==table182[member182]['sha256']
    if member182 not in receipt['files']:store_file(member182,fn182)
    assert receipt['files'][member182]['anonymous']and digest182==receipt['files'][member182]['sha256']
assert set(receipt['files'])==set(names182+docs182)
print('verified',time.ctime(),len(receipt['files']),flush=True)
