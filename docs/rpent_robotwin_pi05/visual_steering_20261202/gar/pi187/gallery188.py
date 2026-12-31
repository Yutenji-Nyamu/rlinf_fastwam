from pathlib import Path
import json,statistics,sys,shutil,html,gzip,math
base=Path(__file__).resolve().parent
folder=Path(sys.argv[1])
site=Path(sys.argv[2])
site.mkdir(exist_ok=True,parents=True)
def load(f):return json.loads(f.read_bytes())
def saved(name):return folder/('audit188-'+name)
diags=load(base/'trajectory50.json')
def plot():
    rows=[r for r in diags['windows'] if r[2]>=15]
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 480" role="img" aria-label="损失均值和三次存档的共享层梯度测量"><rect x="0" y="0" width="1020" height="480" rx="16" fill="#f5f7f4"/><g font-family="system-ui, Microsoft YaHei, sans-serif" fill="#142e39">']
    def label(x,y,s,sz=14,c='#254556',b=400,a='start'):
        out.append(f'<text x="{x}" y="{y}" font-weight="{b}" fill="{c}" font-size="{sz}" text-anchor="{a}">{s}</text>')
    def line(x,y,u,v,c='#dae1df'):
        out.append(f'<path d="M{x},{y} L{u},{v}" stroke="{c}" stroke-width="1"/>')
    label(36,39,'π187　共享动作网络收到的训练信号',23,b=700)
    label(36,69,'左图比较加权后的误差大小，右图比较对同一组参数的影响。',15)
    pal=['#195596','#c45d2a','#108272','#8d5799']
    for i,n in enumerate(['动作','空间','末端','双手相对']):
        label(38+i*110,100,'● '+n,15,pal[i],650)
    label(60,147,'损失均值 · 对数刻度',17,b=620)
    label(562,147,'梯度范数 / 动作梯度 · 对数刻度',17,b=620)
    for side in range(2):
        left=90+side*512
        for k in range(6 if not side else 5):
            num=10**(-1-k) if not side else 10**(1-k)
            y=179+k*(39 if not side else 48.75)
            line(left,y,left+372,y,'#97a4b1'if side and k==1 else '#d4dedb')
            label(left-8,y+5,f'{num:g}'if not side else f'{num*100:g}%',12,a='end')
    def yl(val):return 179+39*(-1-math.log10(val))
    for j,k in enumerate([3,6,4,5]):
        pts=' '.join(f'{90+372*r[1]/50000:.1f},{yl(r[k]):.1f}'for r in rows if r[k]>0 and r[1]<=50000)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{pal[j]}" stroke-width="2.8"/>')
    for k in [0,12500,25000,37500,50000]:label(90+372*k/50000,397,str(k//1000) + (' .5'if k%1000 else '')+'k',12,a='middle')
    for k,s in enumerate(diags['snapshots']):
        x=652+k*132
        label(x,397,f"{s['step']/1000:g}k",13,a='middle')
        for j,key in enumerate(('space','absolute','relative'),1):
            vs=s['ratio'][key]
            for i,a in enumerate(vs):
                out.append(f'<circle cx="{x+(i-1)*10}" cy="{179+48.75*(1-math.log10(a)):.2f}" r="4" fill="{pal[j]}" opacity="0.75"/>')
            if j==1:label(x,170,str(round(100*statistics.median(vs)))+'%',13,pal[1],700,'middle')
    label(37,435,'每 100 步记录，按 2,500 步汇总。',14)
    label(550,435,'每个存档 3 批，每批 64 窗。三列等距展示。',14)
    label(37,459,'右图取动作专家第 1、9、18 层的前馈下投影，橙字为空间项中位数。缺少实测的时间点不连线。',13)
    return ''.join(out)+'</g></svg>'
code=plot().replace(' .5','.5')
(base/'signal50.svg').write_text(code,encoding='utf8')
(site/'signal50.svg').write_text(code,encoding='utf8')
cases=json.loads(gzip.decompress(saved('cases50.json.gz').read_bytes()))
errs=json.loads(gzip.decompress(saved('effect188.json.gz').read_bytes()))
refs=load(saved('hash-keys-50.json'))
tracked={(r['t'],r['s']):r['points'] for r in load(saved('tracking188.json'))}
pictures=site/'images'
pictures.mkdir(exist_ok=True)
for r in cases:
    k=f"{r['t']}-{r['seed']}-pi"
    r['kind']='救回' if r['a'] and not r['p'] else '保住' if r['a'] else '误改' if r['p']else '函数救回' if r['f']else '三方失败'
    r['peers']=[v[:3]for v in r['peers']]
    for i,h in enumerate(r['hist']):
        h['err']=errs[k][i]
        h['tracking']=[a for a in tracked[r['t'],r['seed']] if a[0]==i+1]
        assert len(h['err'])==len(h['edits'])
        h.pop('response')
        h['src']=[]
        source=folder/'astra187/v2'/k/refs[k][i]
        assert load(source/'result.json')['input_sha']==refs[k][i]
        for j in range(4):
            fn=source/f'{j}.png'
            assert fn.read_bytes()[:4]==b'\x89PNG'
            name=f"{k}-{(i if j==3 else h['start'])}-{j}.png"
            if not(pictures/name).exists():shutil.copyfile(fn,pictures/name)
            h['src'].append('images/'+name)
text=(base/'review188.html').read_text(encoding='utf8')
payload=json.dumps(cases,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
(site/'index.html').write_text(text.replace('/*__INPUT__*/[]',payload),encoding='utf8')
print('site',len(cases),len(list(pictures.glob('*.png'))),len(payload))
