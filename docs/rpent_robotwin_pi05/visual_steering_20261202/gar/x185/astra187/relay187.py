"""Astra interactive client. Serve one side per process. Only current observations and generated proposals leave the simulation."""
from desktop187 import *
from free187 import STYLE
from rpent187 import briefing
import re,secrets,base64,shutil,threading,tempfile
EXCHANGE=os.environ.get('GAR187_EXCHANGE','spool')
assert EXCHANGE in ('spool','spoolpi187','spoolx187','budget187','round10pi')
RULES="""World x right, y forward, z up. Each row lists step then left and right [x,y,z in metres at finger pad center, pitch,yaw,roll in degrees, opening 0..1, u,v]. All edits are absolute. For target xyz, use values [x,y,z]. For rotation use [pitch,yaw,roll]. For opening use [fraction]. Combine targets by using the same slot and arm, one entry per field. You choose how many. Accept the shown draft with style keep and empty edits. To regenerate, choose edit with style keep or a new style (normal, fast, careful, lift_high), adding any needed goals. A style-only edit is allowed. Each edit REPLACES all previous goals, so include every goal you want retained. Use only visible evidence. Give a brief observable reason in Chinese."""
point=co.obj(slot={'type':'integer','minimum':1,'maximum':160},arm={'type':'string','enum':['left','right']},target={'type':'string','enum':['opening','xyz','rotation']},values={'type':'array','items':{'type':'number'}})
schema=co.obj(note={'type':'string'},decision={'type':'string','enum':['accept','edit']},style={'type':'string','enum':['keep',*STYLE]},edits={'type':'array','items':point})
def progress_feedback(plan):
    # A new physical observation resets version to one in live187.
    previous=int(re.search(r'Executed \d+ commands\..*?Draft v(\d+)\.',plan)[1])-1
    if previous<4:return ''
    return f'当前观察已连续修改 {previous} 次，期间现场没有推进。仿真一旦判定任务成功就立即停止。请优先判断当前阶段能否有效推进。若反复重画无法改善且本段已能推进，可以接受；若此前仍有实质风险，继续修正。'
def review_delta(x):
    # Only compare present proposal with preceding goals, never with future state or reference labels.
    prior=x.get('prior') or {}
    if not isinstance(prior,dict):return ''
    rows={int(row[0]):row for row in map(json.loads,(line for line in x['plan'].splitlines() if re.match(r'^\[\d+,\[',line)))}
    if x.get('issue'):
        bad=x.get('_ik',[])
        labels=', '.join(f'{side}@{slot}'for slot,side,_ in bad)
        return '上组未应用。'+('逐点逆解未通过 '+labels+'。去掉这些位姿或换腕姿，其他目标需要重新提交。' if labels else '检查输入错误，仅重提可行目标。')
    delta=[]
    for e in prior.get('edits',[]):
        if e['slot'] not in rows:continue
        a=rows[e['slot']][1 if e['arm']=='left' else 2]
        if e['target']=='xyz':
            diff=sum((u-v)**2 for u,v in zip(a[:3],e['values']))**.5
            if diff>.02:delta.append(f"{e['arm']}@{e['slot']} {round(diff*1000)}mm")
        if e['target']=='opening' and abs(e['values'][0]-a[6])>.25:delta.append(f"{e['arm']}@{e['slot']} opening {a[6]:.2f}")
    return ('本次草稿仍偏离上次目标 '+', '.join(delta)+'.' if delta else '')
def ask(x,folder,t):
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'schema.json').write_text(json.dumps(schema))
    cmd=[shutil.which('codex.exe'),'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--disable','apps','--disable','plugins','--disable','shell_tool','--disable','memories','--no-read-memories','--no-subagents','--web-search','disabled','--model',MODEL,'--effort','low','--color','never','--json','--output-schema',str(folder/'schema.json')]
    for i,p in enumerate(x['images']):
        b=base64.b64decode(p,validate=True)
        assert b.startswith(b'\x89PNG') and len(b)<2000000
        img=folder/f'{i}.png';img.write_bytes(b);cmd+=['--image',str(img)]
    prompt='\n'.join((x['context'],briefing(t),RULES,x['plan'],'Preceding decision and any execution issue '+json.dumps([x['prior'],x['issue']],ensure_ascii=False,separators=(',',':'))))
    single=x['plan'].startswith('ONE_PASS_187')
    bounded=x['plan'].startswith('BOUNDED_187')
    v3=x.get('protocol')=='budget10'
    if v3:
        from rpent187 import TASKS
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'pi187'))
        from reviewlimit187 import decision
        prompt='\n'.join([x['context'],decision(x['budget']),TASKS[t],RULES,x['plan'],json.dumps(x['prior'],ensure_ascii=False,separators=(',',':'))])
        feedback=''
    elif bounded:
        from rpent187 import TASKS
        info=x['prior']
        decision='在同一现场最多审阅三次，整局最多八次。accept 立即执行当前稿。edit 用所给完整目标重画，只有有实质变化且还有复审额度才再看，否则直接执行。只给位置时手腕可调整。指定腕姿时严格检查。优先让本段推进，勿重复提出已失败目标。'
        prompt='\n'.join([x['context'],decision,TASKS[t],RULES,x['plan'],json.dumps(info,ensure_ascii=False,separators=(',',':'))])
        feedback=''
    elif single:
        from rpent187 import TASKS
        decision='每次观察只决策一次。GAR 先给 160 步草稿。accept 直接执行。edit 可改风格或给任意所需目标，GAR 以相同噪声重画一次后直接执行。下一次观察来自执行后的新现场。不可达的同手同时刻目标一起剔除，其余目标保留，均无效则执行原稿。请只改关键错误，不必在本段做完整个任务。'
        prompt='\n'.join([x['context'],decision,TASKS[t],RULES.split(' Each edit REPLACES')[0], 'Brief Chinese reason. Use only visible evidence.', x['plan'], json.dumps(x['prior'],ensure_ascii=False)])
        feedback=''
    else:
        feedback=progress_feedback(x['plan'])
        if feedback:
            feedback+=(' 这是有物理步数预算的仿真试验。接受表示实际试跑当前草稿并重新观测，不表示你认为任务会成功。'
                       '重画沿用相同画面和随机噪声，不会更新机器人位置。若已经换过多种目标仍无改善，优先接受试跑以获取新观察。'
                       '预计抓空、未对准、夹爪不听从、可能无法完成任务，均可通过试跑验证。'
                       '若要继续修改，请只采用有新证据的不同策略，说明它为何能改变前几次无效的结果。')
        feedback=(feedback+' '+review_delta(x)).strip()
        if feedback:prompt+='\n'+feedback
    (folder/'input.txt').write_text(prompt,encoding='utf8')
    begin=time.monotonic()
    # Keep durable packets under the experiment. The stateless reviewer needs only the
    # explicit task, four images and schema, with no repository task history.
    with tempfile.TemporaryDirectory(prefix='gar187-review-') as d:
        p=subprocess.run(cmd+['-'],cwd=d,input=prompt.encode(),capture_output=True,timeout=220)
    msgs=[];usage={}
    for line in p.stdout.splitlines():
        try:v=json.loads(line)
        except ValueError:continue
        if v.get('type')=='item.completed' and v['item']['type']=='agent_message':msgs.append(v['item']['text'])
        if v.get('type')=='turn.completed':usage=v.get('usage',{})
    if p.returncode or len(msgs)!=1:raise RuntimeError('no valid response')
    a=json.loads(msgs[0]);a.update(model=MODEL,seconds=round(time.monotonic()-begin,3),usage=usage,prompt_sha=hashlib.sha256(prompt.encode()).hexdigest())
    a['workspace']='isolated-v1'
    a['protocol']='budget10' if v3 else 'bounded187' if bounded else ('onepass187' if single else 'free-v2-retry-observe')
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
def cycle(w,side,mode,cooldown,busy,pool,cap):
    prefix=mode+'/'+EXCHANGE+'/'
    marker=re.compile(r'([0-4])-([0-9]+)-'+side+r'\.([0-9a-f]{64})\.query')
    def pending(s):
        entries=s.listdir_attr(REMOTE+prefix)
        names={r.filename for r in entries}
        return [x.filename for x in sorted(entries,key=lambda z:z.st_mtime)if marker.fullmatch(x.filename)and x.filename[:-5]+'answer'not in names]
    jobs=[j for j in w.transfer(pending)if cooldown.get(j,0)<=time.monotonic()]
    for file in jobs:
        if len(busy)>=cap:break
        if file in busy:continue
        busy[file]=pool.submit(send_one,w,marker,file,prefix,side,mode)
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
        else:
            if side=='pi' and x.get('issue'):
                try:
                    check=json.loads(get(w,prefix+file[:-5]+'ik'))
                    if check['sha']==h:x['_ik']=check['bad']
                except FileNotFoundError:pass
            response=ask(x,p,int(t))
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
    prefix=REMOTE+mode+'/'+EXCHANGE+'/'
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
def serve(side,mode,channel=None):
    assert mode in ('v1','v2') and side in ('x','pi')
    w=channel or SingleChannel()
    done=threading.Event()
    pulse=threading.Thread(target=heartbeat,args=(w,side,mode,done),daemon=True)
    from concurrent.futures import ThreadPoolExecutor
    cooldown={};busy={}
    cap=int(os.environ.get('GAR187_REVIEWS',{'pi':16,'x':3}[side])) if mode=='v2' else 1
    assert cap>0
    pulse.start()
    print('review threads',cap,'mode',mode,flush=True)
    try:
        with ThreadPoolExecutor(max_workers=cap) as pool:
            while not done.is_set() and not(CACHE/mode/('stop-'+side)).exists():
                for item,f in list(busy.items()):
                    if not f.done():continue
                    del busy[item]
                    try:f.result()
                    except Exception as exc:
                        cooldown[item]=time.monotonic()+45
                        print(type(exc).__name__,str(exc)[:72],flush=True)
                if len(busy)<cap:
                    try:cycle(w,side,mode,cooldown,busy,pool,cap)
                    except Exception as exc:
                        print(type(exc).__name__,str(exc)[:72],flush=True)
                        done.wait(2)
                done.wait(.65)
    finally:
        done.set()
        pulse.join()
        w.wire.close()
def standby():
    # Only serve the new paired comparison. No inference during the training period.
    assert EXCHANGE=='round10pi' and os.environ.get('GAR187_REVIEWS')=='16'
    folder=CACHE/'v2'
    folder.mkdir(parents=True,exist_ok=True)
    w=SingleChannel()
    def state(s):
        files=s.listdir(REMOTE+'v2/'+EXCHANGE+'/')
        return 'done' if 'done' in files else 'ready' if 'ready' in files else 'waiting'
    while not (folder/'stop-pi').exists():
        try:status=w.transfer(state)
        except Exception as e:
            print(type(e).__name__,flush=True)
            time.sleep(60)
            continue
        print(time.strftime('%Y-%m-%d %H:%M:%S'),status,MODEL,'isolated-v1',flush=True)
        if status=='ready':
            return serve('pi','v2',w)
        if status=='done':break
        time.sleep(120)
    w.wire.close()
if __name__=='__main__':
    if sys.argv[1:]==['standby']:standby()
    else:serve(sys.argv[1],sys.argv[2])
