"""Astra interactive client. Serve one side per process. Only current observations and generated proposals leave the simulation."""
from desktop187 import *
from free187 import STYLE
from rpent187 import briefing
import re,secrets,base64,shutil,threading
RULES="""World x right, y forward, z up. Each row lists step then left and right [x,y,z in metres at finger pad center, pitch,yaw,roll in degrees, opening 0..1, u,v]. All edits are absolute. For target xyz, use values [x,y,z]. For rotation use [pitch,yaw,roll]. For opening use [fraction]. Combine targets by using the same slot and arm, one entry per field. You choose how many. Accept the shown draft with style keep and empty edits. To regenerate, choose edit with style keep or a new style (normal, fast, careful, lift_high), adding any needed goals. A style-only edit is allowed. Each edit REPLACES all previous goals, so include every goal you want retained. Use only visible evidence. Give a brief observable reason in Chinese."""
point=co.obj(slot={'type':'integer','minimum':1,'maximum':160},arm={'type':'string','enum':['left','right']},target={'type':'string','enum':['opening','xyz','rotation']},values={'type':'array','items':{'type':'number'}})
schema=co.obj(note={'type':'string'},decision={'type':'string','enum':['accept','edit']},style={'type':'string','enum':['keep',*STYLE]},edits={'type':'array','items':point})
def progress_feedback(plan):
    # A new physical observation resets version to one in live187.
    previous=int(re.search(r'Executed \d+ commands\..*?Draft v(\d+)\.',plan)[1])-1
    if previous<4:return ''
    return f'当前观察已连续修改 {previous} 次，期间现场没有推进。仿真一旦判定任务成功就立即停止。请优先判断当前阶段能否有效推进。若反复重画无法改善且本段已能推进，可以接受；若此前仍有实质风险，继续修正。'
def tool_feedback(x):
    before=progress_feedback(x['plan'])
    if before and x.get('issue') and 'unreachable' in x['issue'].lower():
        before+='\n上次修改整组未生效。报错仅列出第一个不可达点，其他目标尚未全部检查。当前看到的草稿没有应用这组目标。仅给位置时会沿用草稿当步的手腕朝向。可以去掉报错点和非必要的远期目标，只保留当前阶段必要的可达目标，或配合改变腕姿。是否接受由你判断。'
    return before
def ask(x,folder,t):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'schema.json').write_text(json.dumps(schema))
    cmd=[shutil.which('codex.exe'),'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--disable','apps','--disable','plugins','--disable','shell_tool','--disable','memories','--no-read-memories','--no-subagents','--web-search','disabled','--model',MODEL,'--effort','low','--color','never','--json','--output-schema',str(folder/'schema.json')]
    for i,p in enumerate(x['images']):
        b=base64.b64decode(p,validate=True)
        assert b.startswith(b'\x89PNG') and len(b)<2000000
        img=folder/f'{i}.png';img.write_bytes(b);cmd+=['--image',str(img)]
    prompt='\n'.join((x['context'],briefing(t),RULES,x['plan'],'Preceding decision and any execution issue '+json.dumps([x['prior'],x['issue']],ensure_ascii=False)))
    feedback=tool_feedback(x)
    if feedback:prompt+='\n'+feedback
    (folder/'input.txt').write_text(prompt,encoding='utf8')
    begin=time.monotonic()
    p=subprocess.run(cmd+['-'],cwd=folder,input=prompt.encode(),capture_output=True,timeout=220)
    msgs=[];usage={}
    for line in p.stdout.splitlines():
        try:v=json.loads(line)
        except ValueError:continue
        if v.get('type')=='item.completed' and v['item']['type']=='agent_message':msgs.append(v['item']['text'])
        if v.get('type')=='turn.completed':usage=v.get('usage',{})
    if p.returncode or len(msgs)!=1:raise RuntimeError('no valid response')
    a=json.loads(msgs[0]);a.update(model=MODEL,seconds=round(time.monotonic()-begin,3),usage=usage,prompt_sha=hashlib.sha256(prompt.encode()).hexdigest())
    if feedback:a['progress_feedback']=feedback
    return a
def transmit(w,target,data):
    payload=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
    p=REMOTE+target
    def send(s):
        try:prior=w.read(s,p)
        except FileNotFoundError:
            tmp=p+'.tmp-'+secrets.token_hex(4)
            with s.open(tmp,'wb')as f:f.write(payload)
            s.rename(tmp,p);prior=w.read(s,p)
        assert prior==payload
    w.transfer(send)
def cycle(w,side,mode,cooldown):
    prefix=mode+'/spool/'
    marker=re.compile(r'([0-4])-([0-9]+)-'+side+r'\.([0-9a-f]{64})\.query')
    def pending(s):
        entries=s.listdir_attr(REMOTE+prefix)
        names={r.filename for r in entries}
        return [x.filename for x in sorted(entries,key=lambda z:z.st_mtime)if marker.fullmatch(x.filename)and x.filename[:-5]+'answer'not in names]
    jobs=[j for j in w.transfer(pending)if cooldown.get(j,0)<=time.monotonic()]
    if not jobs:return False
    file=jobs[0]
    try:send_one(w,marker,file,prefix,side,mode)
    except Exception:
        cooldown[file]=time.monotonic()+45
        raise
    cooldown.pop(file,None)
    return True
def send_one(w,marker,file,prefix,side,mode):
    t,n,h=marker.fullmatch(file).groups()
    key=f'{t}-{n}-{side}'
    p=CACHE/mode/key/h
    record=p/'result.json'
    if record.exists():response=json.loads(record.read_bytes())
    else:
        data=get(w,prefix+file)
        assert hashlib.sha256(data).hexdigest()==h
        x=json.loads(data)
        assert len(x['images'])==4
        if mode=='v1':
            co.advice=advice+'\n'+rules[int(t)]
            response=co.plan(x,p,MODEL)
        else:response=ask(x,p,int(t))
        response['input_sha']=h;put(record,response)
    transmit(w,prefix+file[:-5]+'answer',response)
    print(key,h[:8],response['decision'],response.get('style'),len(response['edits']),response['seconds'],response['note'],flush=True)
    return True
class SingleChannel:
    """Serialize use of the existing authenticated Wire. Inference never holds the lock."""
    def __init__(self):
        self.wire=Wire();self.guard=threading.Lock()
    def transfer(self,operation):
        with self.guard:return self.wire.transfer(operation)
    def read(self,s,p):return self.wire.read(s,p)
def heartbeat(w,side,mode,done):
    prefix=REMOTE+mode+'/spool/'
    while not done.is_set():
        def ping(s):
            try:s.stat(prefix+'done');return True
            except FileNotFoundError:pass
            with s.open(prefix+'pc-'+side,'w')as f:f.write(str(round(time.time())))
            return False
        try:
            if w.transfer(ping):done.set();return
        except Exception as e:
            print('heartbeat',type(e).__name__,str(e)[:72],flush=True)
        done.wait(20)
def serve(side,mode):
    assert mode in ('v1','v2') and side in ('x','pi')
    w=SingleChannel()
    done=threading.Event()
    pulse=threading.Thread(target=heartbeat,args=(w,side,mode,done),daemon=True)
    cooldown={}
    pulse.start()
    try:
        while not done.is_set() and not(CACHE/mode/('stop-'+side)).exists():
            try:
                if not cycle(w,side,mode,cooldown):done.wait(1.5)
            except Exception as exc:
                print(type(exc).__name__,str(exc)[:72],flush=True)
                done.wait(3)
    finally:
        done.set()
        pulse.join()
        w.wire.close()
if __name__=='__main__':serve(sys.argv[1],sys.argv[2])
