"""Paired offline re-review, isolated from the production spool. No ground truth in prompts."""
from pathlib import Path
import sys,json,shutil,subprocess,tempfile,hashlib,time
from concurrent.futures import ThreadPoolExecutor
SET=[(0,53,1),(0,954,0),(1,70,0),(1,74,0),(2,52,0),(2,41,0),(2,261,0),(3,22,0),(3,36,1),(4,138,0),(4,431,0),(1,70,3)]
ADDITION="""只处理最早会妨碍任务的一个动作。检查从闭合前到提起的接触位置，并看夹爪张开时物品会落到哪里。跨过容器边沿后再松手。若仅凭视角或少数采样点无法确认偏差，保留原稿。修改时优先 1–5 个目标，一次只修必要的手和时刻。位置与旋转合计一个目标，开合另算。协作确需更多可以增加。已对准的抓取不重复约束。若重画仍未到，请指出最先需要重新观察或直控的动作，避免把后面整段动作都写成目标。"""
def count(ans):
    return len({(e['arm'],e['slot'],e['target']=='opening')for e in ans['edits']})
def one(v):
    t,s,i=v
    key=f'{t}-{s}-pi'
    code=refs[key][i]
    source=work/'astra187/v2'/key/code
    old=json.loads((source/'result.json').read_text(encoding='utf8'))
    assert old['protocol']=='budget10' and old['input_sha']==code
    return reread(source,old,v,ADDITION,out,dry)
def reread(source,old,v,addition,out,dry):
    body=(source/'input.txt').read_text(encoding='utf8')
    prompt=body+('\n'+addition if addition else '')
    tag=hashlib.sha256(prompt.encode()).hexdigest()
    dest=out/(tag+'.json')
    if dest.exists():return json.loads(dest.read_bytes())
    if dry:return dict(case=v,old=count(old),input=len(body))
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='gar-review-')as tmp:
        d=Path(tmp)
        args=[shutil.which('codex.exe'),'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--disable','apps','--disable','plugins','--disable','shell_tool','--disable','memories','--no-read-memories','--no-subagents','--web-search','disabled','--model','gpt-6.3-astra','--effort','low','--color','never','--json','--output-schema','schema.json']
        shutil.copyfile(source/'schema.json',d/'schema.json')
        for j in range(4):
            pic=str(j)+'.png'
            shutil.copyfile(source/pic,d/pic)
            args+=['--image',pic]
        p=subprocess.run(args+['-'],cwd=d,input=prompt.encode(),capture_output=True,timeout=220)
    answers=[];usage={}
    for raw in p.stdout.splitlines():
        try:r=json.loads(raw)
        except ValueError:continue
        if r.get('type')=='item.completed' and r['item']['type']=='agent_message':answers.append(json.loads(r['item']['text']))
        if r.get('type')=='turn.completed':usage=r.get('usage',{})
    assert p.returncode==0 and len(answers)==1 and usage
    a=answers[0]
    result=dict(case=v,original=old['decision'],old=count(old),now=count(a),decision=a['decision'],answer=a,usage=usage,seconds=round(time.monotonic()-started,2))
    dest.write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
    return result
if __name__=='__main__':
    work=Path(sys.argv[1]).resolve()
    refs=json.loads((work/'audit188-hash-keys-50.json').read_bytes())
    out=work/'pilot188'
    out.mkdir(exist_ok=True)
    dry=sys.argv[2:]!=['review']
    with ThreadPoolExecutor(3)as pool:
        responses=list(pool.map(one,SET))
    print(len(responses),[(r['case'],r['old'],r.get('now')) for r in responses])
    if not dry:(out/'reviewed.json').write_text(json.dumps(responses,ensure_ascii=False),encoding='utf8')
