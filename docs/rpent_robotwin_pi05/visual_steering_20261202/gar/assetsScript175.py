"""Regenerate the GAR cabinet inventory from release receipts and verify all nine source triples."""
from pathlib import Path
import numpy as np
import hashlib,io,json,zipfile,sys
def read(path):return json.loads(path.read_bytes())
def url(archive,name):return 'https://www.modelscope.cn/datasets/'+archive['repo']+'/resolve/master/'+archive['version']+'/'+name
def build(g,video_receipt,source_receipt,video_file):
    a=read(g/'assets170.json')
    b=read(g/'archive174.json')
    a['date']='2026-12-25'
    for name,v in b['groups'].items():
        assert v['n']==192 and v['real_rgb_times']==v['calls']+192 and b['files'][name]['anonymous']
        assert b['files'][name]['sha256']==v['sha256']
        a['groups'].append(dict(group='GAR 170',name=name,episodes=v['n'],success=v['success'],actions=v['actions'],
             calls=v['calls'],videos=v['n'],url=url(b,name),sha256=v['sha256'],video_type='observation_updates'))
    rows=a['groups']
    assert len(rows)==len(set(x['url']for x in rows))==118
    a['summary']=dict(groups=len(rows),episodes=sum(x['episodes']for x in rows),actions=sum(x['actions']for x in rows),
          model_calls=sum(x['calls'] for x in rows),decision_videos=sum(x['videos']for x in rows))
    assert (a['summary']['episodes'],a['summary']['decision_videos'])==(22656,19008)
    for w in b['models']:
        path=w['path']+'/actor/model_state_dict/full_weights.pt'
        item=w['files'][path]
        assert w['verified']==len(w['files']) and item['bytes']>0
        a['weights'][Path(w['path']).name]=dict(path=path,sha256=item['sha256'],bytes=item['bytes'])
    assert len(a['weights'])==7
    for k,archive,name in (('follow170',b,'gar170-follow.zip'),('recovery9',b['recovery'],'gar170-recovery9.zip')):
        a[k]=dict(archive['files'][name],url=url(archive,name))
    films=read(g/'films174.json')
    assert len(films)==9
    def receipt(doc):
        assert not doc['draft'] and all(v['state']=='uploaded'for v in doc['assets'])
        return dict(release=doc['html_url'],assets=[{k:v[k]for k in ('name','size','digest','browser_download_url')}for v in doc['assets']])
    a['source170']=receipt(read(source_receipt))
    movies=receipt(read(video_receipt))
    urls={v['name']:v['browser_download_url']for v in movies['assets']}
    zipitem=next(v for v in movies['assets'] if v['name']==video_file.name)
    with video_file.open('rb') as f:assert 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest()==zipitem['digest']
    with zipfile.ZipFile(video_file)as z:
        names=z.namelist()
        assert sum(x.endswith('.mp4')for x in names)==18
        assert sum(x.endswith('.npz')for x in names)==27
        for row in films:
            for i,route in enumerate(row['routes']):
                path='source/'+str(row['seed'])+'-'+str(i)+'.npz'
                raw=z.read(path)
                assert hashlib.sha256(raw).hexdigest()==route['source_sha256']
                with np.load(io.BytesIO(raw),allow_pickle=False)as d:
                    for k,shape in [('rgb',(51,3,240,320,3)),('commands',(50,14)),('q',(51,14)),('tcp',(51,2,7)),('target',(6,)),('world',(51,2,3))]:
                        assert d[k].shape==shape and np.isfinite(d[k]).all()
    a['follow_movies170']=dict(**movies,groups=9,branches=27,frames_per_camera=51,images=4131,
        model_steps=1350,coverage='one continuous 50-step model segment per branch',items=films)
    page=(g/'assets170.html').read_text(encoding='utf8')
    start=page.index('const db=')+len('const db=')
    end=page.index(',names={',start)
    page=page[:start]+json.dumps(rows,ensure_ascii=False,separators=(',',':'))+page[end:]
    page=page.replace('12 月 24 日　/　99 组固定初景评测　/　19,008 局','12 月 25 日　/　118 组固定初景评测　/　22,656 局')
    page=page.replace('15,360 段录像','19,008 段录像').replace('assets170.json','assets175.json')
    page=page.replace(',names={',',names={"GAR 170":"全轨迹 GAR 170",').replace('{"gar117-raw-50000":','{"gar170-style-100000":"综合 100k","gar170-style-93000":"快速 93k","gar117-raw-50000":')
    bundle=urls[video_file.name]
    links=''.join(f'<a href="{urls[str(k)+"-marked.mp4"]}">{k} {title} ↗</a>'for k,title in [(340,'搬运'),(199,'抓取'),(70,'握把')])
    extra=f"""<section class="quick">
<a href="{bundle}"><b>连续动作 · 9 组三栏对照 ↗</b><span>每条连续 50 步，含原画、标记、三视图、关节和动作。下载后打开 index.html。</span></a>
<a href="{a['follow170']['url']}"><b>数值对照 · 3 份权重 ↗</b><span>每份权重检查 93 个现场，共 1,320 个提案。可按同一现场比较目标和输出。</span></a>
<a href="{a['recovery9']['url']}"><b>新恢复轨迹 · 9 条 ↗</b><span>接管至成功，逐步三视图和实际关节。下一版增量，未计入本轮训练。</span></a>
</section><div class="links"><b>直接看三栏</b>{links}<a href="{a['source170']['release']}">93k / 100k 完整源码 ↗</a></div>
<p>抓取 104、199、223　·　握把 70、198、234　·　搬运 340、370、129。每组三条路线，固定现场，只换一个动作目标。</p>"""
    page=page.replace('<section class="quick">',extra+'<section class="quick">',1).replace('本轮 GAR 170 从单任务','GAR 170 从单任务').replace('看模型如何搬运','44k 早期搬运对照')
    assert '99 组固定' not in page and page.count('GAR-170-follow-nine.zip')==1
    (g/'assets175.json').write_text(json.dumps(a,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (g/'assets175.html').write_text(page,encoding='utf8')
    print(a['summary'])
if __name__=='__main__':build(Path(__file__).parent,*map(Path,sys.argv[1:]))
