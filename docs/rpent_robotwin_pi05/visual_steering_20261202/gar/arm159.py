"""Place 159 at the completed-80k boundary of the existing 5/6 owner, before all queued evaluation."""
import json,os,sys,subprocess,time,hashlib
from pathlib import Path
from switch155 import M,G,B,read,write
from handoff158 import Q,D,J,F,sha,inputs,chain,ORIGINAL,BASE
from build159 import W,directory
H=M/'handoff158.py'
ORIG=D/'handoff158.before159'
POINT='        try:take()'
NEW="""        try:
            take()
            with (G/'handoff159/owner.log').open('a')as log:
                p=subprocess.run([sys.executable,'-Bu',M/'serve159.py','run'],cwd=B,stdout=log,stderr=subprocess.STDOUT)
            print('159 returned',p.returncode,flush=True)
            if p.returncode:raise RuntimeError('159 service failed, see handoff159/owner.log')"""
def payload():
    s=[M/x for x in ['serve159.py','arm159.py','build159.py','test159.py','maps159.py','mem159.py','style_data159.py',
      'style_cache159.py','recovery159.py','capture159.py','eval159.py','reply159.py','response159.py','pack159.py',
      'pub159.py','restore159.py','guide159.md','switch155.py','run152.py','map158.py','dense158.py']]
    s.extend([D/'manifest159.json',W/'focus.json'])
    for w,l in [(32,12),(64,12),(64,6)]:
        h=directory(w,l)
        s.extend(h/x for x in ('train142.py','train142_worker.py','style_cache152.py','style_data152.py','storage159.py','mem159.py','gar_prefix130.py','gar_cache124.py','gar_worker117.py','train142_data.py'))
    s.extend(sorted((G/'eval155ext').glob('*.py')))
    return {str(p.relative_to(G)):sha(p)for p in s}
def active():
    q=read(Q);launch=max(J.glob('launches/*'))
    identity=read(launch/'driver-identity.json')
    assert q['stage']=='gar152_extend154' and q['target']==80000 and q['cards']==identity['physical_gpus']==[5,6]
    seq=chain(identity['pid'],[launch/'acceptance_driver.py',G/'train154/train142.py',M/'extension154.py',M/'resume157.py',M/'gate157.py'])
    assert seq[0][1]==identity['start']and seq[2][0]==q['pid']
    prior=read(M/'queue158.json')
    assert sha(F)==prior['hook']and sha(ORIGINAL)==BASE and prior['source']==inputs()
    assert not (D/'started').exists() and not (J.parent/'gar159-one').exists()
    return prior
def check():
    from serve159 import choose
    import pack159
    a=read(M/'draw159.json'); b=read(M/'tested159.json'); c=read(M/'eval159.json')
    assert a['draws']==3200000 and a['lost']==0 and a['decision_hit']==6503 and a['starts']==116079
    assert all(abs(a[k]/3200000-.16)<.002 for k in ('normal','fast','careful','lift_high','recovery'))
    assert .199<a['follow']/3200000<.201
    assert [v['readback_rows']for v in b]==[16,32,32]and all(v['steps']==100000 and v['starts']==116079 for v in b)
    assert [p['lanes']for p in c['plans']]==[24]*3 and c['groups']==19 and c['episodes']==3648
    assert sum(map(len,pack159.groups().values()))==390
    r=dict(batch=32,layers=12,ok=True,updated=True,samples_s=90,hits=[8,8])
    q=dict(r,batch=64,samples_s=105,hits=[10,10],reserved_gib=[73,74])
    assert choose([r,q])==[(64,12),(32,12)]
    assert choose([r,dict(q,samples_s=95)])==choose([r,dict(q,reserved_gib=[79,78])])==[(32,12)]
    assert choose([r,dict(q,ok=False),dict(q,layers=6)])[0]==(64,6)
    assert read(G/'handoff155/choice.json')['width']==24
    return dict(steps=100000,save=500,base='single-task-50000',starts=116079,episodes_added=390,frames=105852,
        cards=[5,6],stages=['finish_80000','capture_158','short_B32_B64','complete_recovery','production_probe',
        'train_159','eval_159','eval_154','careful_155','return_existing_AB'],batch_candidates=[[32,12],[64,12],[64,6]],
        retention=[100000,'minimum-distinct-500',90000],groups=19,episodes=3648,lanes=24,follow=93,source=payload())
def arm(mode):
    info=check()
    prior=active()
    src=H.read_text()
    if mode=='verify':
        q=read(M/'queue159.json')
        assert q['status']=='armed' and q['source']==info['source'] and src.replace(NEW,POINT)==ORIG.read_text()
        assert prior['then']=='gar159_before_eval154'and prior['source']==inputs()
        print('confirmed',q['steps'],q['episodes'],len(q['source']),read(J/'retention118.json')['latest'])
        return
    assert src.count(POINT)==1 and NEW not in src
    text=src.replace(POINT,NEW)
    compile(text,H.name,'exec')
    assert text.replace(NEW,POINT)==src and text.count("'serve159.py','run'")==1
    info.update(status='armed'if mode=='start'else'tested',time=time.time(),previous=sha(H),
      hook=hashlib.sha256(text.encode()).hexdigest(),previous_save=read(J/'retention118.json')['latest'])
    if mode=='start':
        assert not ORIG.exists()
        write(ORIG,src)
        write(D/'queue158.before159',prior)
        assert active()==prior
        try:
            write(M/'queue159.json',info)
            write(H,text)
            prior['source'][str(H.relative_to(G))]=sha(H)
            prior['then']='gar159_before_eval154'
            prior['formal']='gar159'
            write(M/'queue158.json',prior)
            assert active()==prior and sha(H)==info['hook']and sha(ORIG)==info['previous']
        except BaseException:
            write(H,src);write(M/'queue158.json',read(D/'queue158.before159'))
            raise
    else:write(W/'preflight.json',info)
    print(info['status'],info['previous_save'],len(info['source']),info['stages'])
if __name__=='__main__':arm(sys.argv[1])
