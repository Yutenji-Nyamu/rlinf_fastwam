"""Build an offline viewer from three archived controlled experiments and their paired demonstrations."""
import base64, json, io, zipfile, sys
from pathlib import Path
from PIL import Image
import numpy as np

LABELS={340:'魔方',201:'黄红牌盒',144:'蓝色牌盒'}
def build(dest, paths):
    dest.mkdir(exist_ok=True,parents=True)
    out, table, series, names = {}, [], {}, {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            doc=json.loads(z.read('cases.json'))
            for key in ('model','step','source','noise_seed','summary'):
                assert out.setdefault(key,doc[key])==doc[key]
            for s in doc['scenes']:
                seed=s['seed']
                if seed not in LABELS:continue
                assert seed not in series
                series[seed]=s
                s['label']=LABELS[seed]
                k=s['slot']
                assert len(s['routes'])==3
                def picture(n):
                    picture=z.read(n)
                    if n.endswith('/input.png'):
                        return 'data:image/png;base64,'+base64.b64encode(picture).decode()
                    buffer=io.BytesIO()
                    with Image.open(io.BytesIO(picture))as im:im.save(buffer,format='JPEG',quality=91,subsampling=0)
                    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
                s['input']=picture(f'{seed}/input.png')
                for i,r in enumerate(s['routes']):
                    assert r['rgb_diff']==0 and r['same_demo_frame']
                    prefix=f'{seed}/{i}'
                    names[prefix+'/motion.npz']=z.read(prefix+'/motion.npz')
                    with np.load(io.BytesIO(names[prefix+'/motion.npz']))as f:
                        assert np.allclose(f['commands'][k-1,:6],r['output'],atol=1e-6)
                        assert np.array_equal(f['teacher'][k,:6],f['goal'])
                        if not i:state=f['initial_state']
                        assert np.array_equal(f['initial_state'],state)
                    r['pictures']=[picture(prefix+'/'+str(j)+'.png')for j in range(51)]
                    assert len(r['tcp'])==len(r['obj'])==len(r['plan'])==len(r['raw'])==51
                    assert np.allclose(r['tcp'][0],r['raw'][0][6:9])
                    assert np.allclose(r['obj'][0],r['raw'][0][:3])
                    dz=lambda a:round(100*(a[2]-r['tcp'][0][2]),3)
                    height=lambda j:round(100*(r['obj'][j][2]-r['obj'][0][2]),3)
                    table.append(dict(seed=seed,start=s['at'],step=k,level=r['level'],target_tcp_cm=dz(r['goal']),
                                measured_tcp_cm=dz(r['tcp'][k]),measured_object_cm=height(k),
                                object_at_50_cm=height(50),target_joint3_deg=round(float(np.rad2deg(r['target'][2])),3),
                                generated_joint3_deg=round(float(np.rad2deg(r['output'][2])),3)))
    out['scenes']=[series[k]for k in LABELS]
    template=Path(__file__).with_name('carry167.html').read_text('utf8')
    embed=json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    html=template.replace('__PACK__',embed)
    (dest/'index.html').write_text(html,'utf8')
    for s in out['scenes']:
        del s['input']
        for r in s['routes']:del r['pictures']
    metrics={k:v for k,v in out.items()if k!='scenes'}
    metrics['rows']=table
    (dest/'results167.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n','utf8')
    with zipfile.ZipFile(dest/'trajectories.zip','w',8)as z:
        z.writestr('cases.json',json.dumps(out,ensure_ascii=False,separators=(',',':')))
        z.write(dest/'results167.json','results167.json')
        for n,b in names.items():z.writestr(n,b)
        z.writestr('README.md',"""# GAR 44k 搬运三组对照
340、201、144 各自固定同一初景、相机、状态、任务与随机种子 143。0、1、2 目录依次为低、中、高路线。每条记录含 50 个模型动作。没有继续完成放置。
motion.npz 中 commands 是 50 × 14 的实发模型动作，initial_state 是 14 维起始状态，goal 为左臂 6 关节目标，teacher 为含初态的 51 行示范关节状态。physics 各行依次为仿真实测左末端 XYZ、物品 XYZ 和 14 维关节与夹爪目标。第 0 行未执行，第 i 行完成了 i 步。
cases.json 的 slot 从 1 计数。plan 为模型动作正运动学得到的左末端，tcp、obj 是本轮模型物理回放。demo 是示范的正运动学结果，raw 是示范逐帧物理量，物品在前三列，左末端在第 7–9 列。距离单位米，关节角弧度。results167.json 为厘米和角度摘要。""")
    print(len(table),len(html),[(a['seed'],a['measured_object_cm'])for a in table])
if __name__=='__main__':
    build(Path(sys.argv[1]),[Path(x)for x in sys.argv[2:]])
