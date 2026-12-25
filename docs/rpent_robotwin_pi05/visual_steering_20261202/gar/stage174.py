"""H100 evaluation deployment. Adapt only the local proposal contract, never the shared H50 jobs."""
from build174 import M,T,W,G,B,J,read,write,edit,put,span,PY,ENV
from pathlib import Path
import os,subprocess
D=G/'eval174ext'
def build():
    D.mkdir(exist_ok=True)
    for f in (G/'eval155ext').glob('*.py'):
        s=f.read_text()
        if f.name=='eval142.py':
            s=s.replace("'(50, 1, 700)'","'(100, 1, 700)'")
            s=s.replace("'not end < row[\"end\"] <= min(end + 50, length)'","'not end < row[\"end\"] <= min(end + 100, length)'")
            s=s.replace("pairs=[\n","pairs=[('range(1, 51)','range(1, 101)'),\n",1)
        if f.name in ('eval142_policy.py','verify148.py','react_eval142.py','record142.py','reactive142.py'):
            s=s.replace('(50,14)','(100,14)').replace('50,32)','100,32)').replace('H50','H100')
            s=s.replace('start+50','start+100').replace('start<=50','start<=100').replace('t+50,700','t+100,700')
        if f.name=='eval142_policy.py':
            s=s.replace("code=inspect.getsource(cache.infer)","code=inspect.getsource(cache.infer).replace('(50,14)','(100,14)')")
            s=edit(s,"        adapt(resident)","""        adapt(resident)
        from bind174 import install_horizon
        install_horizon(policy,resident)""")
        if f.name=='reactive142.py':
            s=s.replace('min(50,700-t)','min(100,700-t)').replace('len(q)<=50','len(q)<=100').replace('len(self.history)==51','len(self.history)==101')
        if f.name=='verify148.py':
            s=s.replace('self.engine._query(np.asarray(actions,float),','self.engine._query(np.asarray(actions[:700-t],float),')
        if f.name=='route141.py':
            s=s.replace('len(proposal)<=50','len(proposal)<=100').replace('len(proposed)<=50','len(proposed)<=100')
        if f.name in ('route141_all_policy.py','route141_all_early.py'):
            s=s.replace('len(proposal)<=50','len(proposal)<=100').replace('len(states)==50','len(states)==100').replace('len(r)!=51','len(r)!=101')
        if f.name=='route141_all_policy.py':
            s=edit(s,'if dropped(alarm,signals[-1]):',"if dropped(alarm,signals[-1]) or (alarm['route']=='prevent' and decision['route']=='review' and alarm['cut']>t):")
            check='        alarm=low_slip(history[0],window,alarm) or alarm'
            s=edit(s,check,check+"""
        if t==0 and alarm['reason']=='empty_grip':
            alarm=strong_push(history[0,:3],states[:,:3]) or alarm""")
        if f.name=='reactive142.py':
            line="        row.setdefault('reason','clear')"
            s=edit(s,line,"""        from descent174 import descent
        shadow=descent(self.history[0],np.asarray(self.history[t:]),proposal[:len(self.history)-t-1],t)
        if shadow:row['descent_observation']=shadow
"""+line)
        put(D/f.name,s)
    put(D/'bind174.py',(M/'bind174.py').read_text())
    import shutil
    for f in (G/'eval155ext').glob('*.json'):
        shutil.copy2(f,D/f.name)
    put(D/'descent174.py',(M/'descent174.py').read_text())
    s=(M/'eval170.py').read_text().replace('eval155ext','eval174ext').replace('gar170-one','gar174-one').replace('handoff170','handoff174').replace('train170_eval','train174_eval').replace('eval170.json','eval174.json')
    s=edit(s,'        compile(txt',"""        txt=txt.replace('horizon=50,','horizon=100,').replace('actions.shape!=(50,14)','actions.shape!=(100,14)')
        token='from robots.robotwin.pi05 import Pi05VLAClient, policy_input'
        txt=edit(txt,token,f'sys.path.insert(0,{str(D)!r})\\nfrom bind174 import contract\\ncontract()\\n'+token)
        assert 'horizon=100,'in txt and 'actions.shape!=(100,14)'in txt
        compile(txt""")
    s=edit(s,"        from switch155 import monitor","""        import switch155
        switch155.W=G/'handoff174'
        from switch155 import monitor""")
    s=edit(s,"steps=[(best,[5,6,7,8,9,10,11,12,13,14,15]),(last,[5,6,7,8]),(ninety,[5,6,7,8])]","steps=[(best,[5,6,7,8]),(last,[5]),(ninety,[5])]")
    s=s.replace('Nineteen','Six').replace('==19\n','==6\n').replace('groups=19','groups=6').replace('episodes=3648','episodes=1152').replace('[4,4,11]','[1,1,4]').replace('from metrics152 import','from metrics174 import')
    s=s.replace('gar152-one/checkpoints','gar170-one/checkpoints').replace('(50000,44000,45000)','(100000,93000,90000)')
    s=s.replace("if small:steps=[(best,[5,6,10,13])]","if small:steps=[(best,[5])]")
    s=s.replace('follow=93,cards=[5,6],profiles=STYLES','follow=163,near=93,far=70,cards=[5,6],profiles={k:STYLES[k] for k in (5,6,7,8)}')
    put(M/'eval174.py',s)
    put(M/'metrics174.py',(M/'metrics152.py').read_text().replace('[:50,:14]','[:100,:14]').replace('(50,14)','(100,14)'))
    put(M/'reply174.py',(M/'reply170.py').read_text().replace('eval148','eval174ext').replace('handoff170','handoff174').replace('response159','response174').replace("['groups']==93","['groups']==163"))
if __name__=='__main__':
    build()
    subprocess.run([PY,'-Bu',M/'eval174.py','plan'],cwd=B,env=dict(ENV,PYTHONPATH=str(B/'ops'),CUDA_VISIBLE_DEVICES=''),check=True)
    print('OK PLAN',read(W/'eval174.json'))
