"""Extract 16 marked training frames from the specified recovery and lay them out in time order."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

SHOWN = [0, 32, 98, 172, 250, 326, 398, 478, 479, 598, 767, 1108, 1451, 1453]
CASE = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/collected-random-review-1206/recovered-blocks_ranking_size-100062')
PHRASES = ['右手取小青块', '小青块放右侧', '左手取中绿块', '中绿块放中间',
           '左手取大黄块', '首次放置大黄块', '首次摆放后', '左手重抓大黄块',
           '把大黄块调到左侧', '排列完成']


def extract(archive):
    import pyarrow.parquet as pq
    finished = json.loads((CASE/'finished.json').read_bytes())
    label = json.loads((CASE/'annotations/blocks_ranking_size/episode_000000.json').read_bytes())
    stages = label['segments']
    joint = CASE/finished.get('joint_directory','joint')
    head = 'observation.images.cam_high'
    table = pq.read_table(joint/'data/chunk-000/episode_000000.parquet', columns=[head])
    assert table.num_rows == finished['frames'] == 1454 and finished['seed'] == 100062
    assert len(stages) == len(PHRASES) and 'reposition' in stages[7]['semantic_phase'] and 'transport' in stages[8]['semantic_phase']
    release=next(e['native_frame'] for e in stages[8]['verified_events'] if e['kind']=='release' and e['arm']=='left')
    extra = [stages[8]['start_frame'],release]
    frames = sorted(set(SHOWN+extra))
    assert len(frames)==16 and frames[7:9]==[478,479]
    rows = []
    with ZipFile(archive,'w') as out:
        for f in frames:
            stage = next(i for i,s in enumerate(stages) if s['start_frame']<=f<=s['end_frame'])
            info=table[head][f].as_py()
            data=info['bytes'] if info.get('bytes') else (joint/info['path']).read_bytes()
            out.writestr(f'{f}.rgb',data)
            rows.append(dict(frame=f,stage=stage,extra=f in extra))
        out.writestr('frames.json',json.dumps(rows))
    print(json.dumps(dict(seed=100062,frames=frames,recovery_starts=479,added=extra)))


def render(archive, dst):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    bold=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',24)
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',34)
    w,h=384,288
    pad,gutter,header,caption=16,10,97,47
    canvas=Image.new('RGB',(2*pad+4*w+3*gutter,header+4*(h+caption)+3*gutter+pad),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((pad,8),'按尺寸排列积木   ·   Seed 100062',font=title,fill='#182532')
    draw.text((pad,57),'1,454 个动作   |   上两行是原前缀 0–478 帧，下两行是成功恢复 479–1453 帧',font=font,fill='#365062')
    with ZipFile(archive) as src:
        for i,r in enumerate(json.loads(src.read('frames.json'))):
            f=r['frame']
            x=pad+(i%4)*(w+gutter)
            y=header+(i//4)*(h+caption+gutter)
            with Image.open(io.BytesIO(src.read(f'{f}.rgb'))) as frame:
                assert frame.width*3==frame.height*4
                canvas.paste(frame.convert('RGB').resize((w,h),Image.Resampling.LANCZOS),(x,y))
            draw.rectangle((x,y+h,x+w-1,y+h+caption-1),fill='#eef3f6' if f<479 else '#e6f3ed')
            draw.text((x+9,y+h+5),f'{f:04d}',font=bold,fill='#183a4f')
            draw.text((x+85,y+h+7),PHRASES[r['stage']],font=font,fill='#1d2c33')
    canvas.save(dst,optimize=True)
    print(f'{dst} {canvas.width}x{canvas.height}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['extract','render'])
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    args=parser.parse_args()
    if args.mode=='extract':
        extract(args.archive)
    else:
        if not args.output:
            parser.error('render requires an output PNG')
        render(args.archive,args.output)
