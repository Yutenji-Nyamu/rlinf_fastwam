"""Render an offline, paired trajectory viewer. Keep images and full receipts local."""
from pathlib import Path
import json, gzip, sys, re, shutil

HERE=Path(__file__).resolve().parent
TASKS=['抽屉','交接','提篮','双罐','扫码']

def build(private,site,results):
    trials=json.loads(results.read_bytes())['rows']
    assert len(trials)==len({(r['task'],r['seed'])for r in trials})==32
    ref={(r['t'],r['seed']):r for r in json.loads(gzip.decompress((private/'audit188-cases50.json.gz').read_bytes()))}
    hist={(r['task'],r['seed']):r for r in json.loads((HERE/'all240-188.json').read_bytes())}
    detail=HERE/'stages188.json'
    stages={(v['t'],v['s']):v['trials'] for v in json.loads(detail.read_bytes())}if detail.is_file()else {}
    folder=site/'compare'
    folder.mkdir(exist_ok=True)
    rows=[]
    for r in trials:
        t,s=r['task'],r['seed']
        key=f'{int(t)}-{int(s)}'
        h=hist[TASKS[t],s]
        prior=ref[t,s]
        assert h['astra']==r['old'] and len(r['reasons'])==r['calls']
        old=[]
        for i,k in enumerate(prior['hist']):
            src=[f"images/{key}-pi-{i if j==3 else k['start']}-{j}.png"for j in (3,0,1,2)]
            assert all((site/f).is_file()for f in src),src
            old.append([k['start'],'收' if k['decision']=='accept' else str(k['count']),k['note'],src])
        new=[]
        for i,k in enumerate(r['reasons']):
            assert re.fullmatch('[a-f0-9]{64}',k['input'])
            src=[]
            for j in (3,0,1,2):
                file=private/'astra187/pure188'/key/k['input']/f'{j}.png'
                dest=folder/f'{key}-{i}-{j}.png'
                assert file.is_file(),file.name
                if not dest.exists() or file.read_bytes()!=dest.read_bytes():
                    shutil.copyfile(file,dest)
                src.append('compare/'+dest.name)
            new.append([k['begin'],k['decision'],k['reason'],src])
        rows.append(dict(key=key,t=TASKS[t],s=s,g=h['group'],gar=h['gar'],rule=h['rule'],a=bool(r['old']),b=bool(r['new']),
                         old=old,new=new,steps=[r['before'],r['steps']],phase=h['stage'],drafts=stages.get((t,s),[])))
    data=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    out=site/'contrast188.html'
    out.write_text(PAGE.replace('__DATA__',data),encoding='utf8')
    print(out,len(rows),sum(len(r['new'])for r in rows))

PAGE="""<!doctype html><html lang=zh><meta charset=utf-8>
<title>π187 · Astra 审阅对照</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{background:#f3f5f5;color:#202c35;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;margin:auto;max-width:1350px;padding:2vw}
h1{font-size:25px;margin:0} h2{font-size:20px;margin:8px 0} h3{margin:0 0 8px} p{margin:.5em 0}
button,a{color:#13545b;background:white;border:1px solid #c9d8d8;border-radius:6px;font:inherit;margin:2px;padding:4px 10px;cursor:pointer}
.active{background:#10515b;color:white} .ok{color:#08764f} .bad{color:#ab4522}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}
section{background:white;padding:14px;border-radius:10px} small{color:#496473}
img{width:100%;display:block}.photos{display:grid;grid-template-columns:repeat(3,1fr);gap:3px;margin-top:3px}
.note{min-height:4.7em}.turns{min-height:50px} @media(max-width:780px){main{display:block}section{margin-bottom:15px}}
</style>
<h1>π187 同一初景，两套审阅方式</h1>
<p id=summary></p><nav id=tasks></nav><div id=seeds></div><h2 id=title></h2>
<div id="stages"></div><small>点轮次查看模型所见草稿。箭头前为审阅次序，箭头后为当轮引导数。两列可按实际进度分别翻看。</small>
<main><section id=old></section><section id=new></section></main>
<script>
const rows=__DATA__, by=id=>document.getElementById(id);
function add(node,tag,str='',cls=''){let e=document.createElement(tag);e.textContent=str;e.className=cls;node.appendChild(e);return e}
function btn(node,text,yes,fn){const b=add(node,'button',text,yes?'active':'');b.onclick=fn}
function sum(k){return rows.filter(r=>r[k]).length}
by('summary').textContent='特选 32 景 · 原协议成功 '+sum('a')+' 景，调整后成功 '+sum('b')+' 景。两组都使用 50k 权重。选景包含已知失败，不能用该比例推算五题总成绩。';
function col(r,k,i){
 const node=by(k),v=Number(k==='new'),ok=v?r.b:r.a,rec=r[k][i];node.replaceChildren();
 add(node,'h3',(v?'新提示、可退稿、6 / 18':'原提示、3 / 10')+' · '+(ok?'成功':'失败')+' · '+r.steps[v]+' 步 · '+r[k].length+' 次',ok?'ok':'bad');
 const turns=add(node,'div','','turns');
 r[k].forEach((z,j)=>btn(turns,(j+1)+' → '+z[1],i===j,()=>col(r,k,j)));
 add(node,'strong','已执行 '+rec[0]+' 步 · '+(rec[1]==='收'?'接受当前草稿':rec[1]==='退'?'执行本段最初原稿':'重画，使用 '+rec[1]+' 个目标'));
 add(node,'p',rec[2],'note');
 const draw=(dst,f)=>{let b=add(dst,'img');b.src=f;b.alt='现场和动作投影';b.onclick=()=>window.open(f,'_blank','noopener')};
 draw(node,rec[3][0]);const strip=add(node,'div','','photos');rec[3].slice(1).forEach(f=>draw(strip,f));
}
function render(){
 const r=rows.find(r=>r.key===location.hash.slice(1))||rows[0];
 ['tasks','seeds','title'].forEach(id=>by(id).replaceChildren());
 for(const t of new Set(rows.map(r=>r.t)))btn(by('tasks'),t,t===r.t,()=>location.hash=rows.find(z=>z.t===t).key);
 for(const x of rows.filter(x=>x.t===r.t))btn(by('seeds'),x.s+' '+(x.a?'成':'败')+'→'+(x.b?'成':'败'),x===r,()=>location.hash=x.key);
 add(by('title'),'span',r.t+' '+r.s+' · 旧版'+r.g+' · 纯 GAR '+(r.gar?'成功':'失败')+' · 特权函数 '+(r.rule?'成功':'失败'));
 add(by('title'),'a','原始三方记录').href='./#'+r.key;
 const stage=by('stages');stage.replaceChildren();
 if(r.drafts.length){
  add(stage,'strong','首段各稿独立物理回放 · '+(r.t==='扫码'?'两件物体分别抬升':'第一件物体抬升')+'（毫米）');
  r.drafts.forEach((d,j)=>{
   let label=(j===0?'原稿':j===r.drafts.length-1?'实际执行':'第'+j+'次后')+' '+(r.t==='扫码'?d.peak.join(' / '):d.peak[0]);
   if(d.success)label+=' · 通过';
   if(d.draft===r.drafts.length-1){const b=add(stage,'button',label,'active');b.disabled=true;b.title='最后一次修改后直接执行，未再渲染审阅图。'}
   else btn(stage,label,j===r.drafts.length-1,()=>col(r,'new',d.draft));
  });
  add(stage,'p','数据为各稿从相同初景执行至首段结束或官方成功的最大抬升。只抬起来不代表完成任务。下方显示当轮模型看到的方案。');
 }
 col(r,'old',0);col(r,'new',0)
}
window.onhashchange=render;render();
</script></html>"""

if __name__=='__main__':
    build(*[Path(s).resolve() for s in sys.argv[1:]])
