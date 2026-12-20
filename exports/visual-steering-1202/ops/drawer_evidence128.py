"""Export policy-call images (not continuous footage) and exact per-seed records, CPU only."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAG = 'cabinet-joint113-reopen113-early-22500-27000'
BASE = 'cabinet-joint113-prevent113-early-22500'
ROUTES = ['regrasp','recenter','prevent','reopen']


def read(p):
    return json.loads(p.read_bytes())


def put(z, name, value):
    if type(value) != bytes:
        value = (json.dumps(value, ensure_ascii=False, separators=(',',':')) + '\n').encode()
    if name.endswith(('.json','.jsonl')):
        assert all(x not in value for x in (b'/home/', b'/data/', b'/data2/', b'://', b'Bearer '))
    z.writestr(ZipInfo(name), value)


def video(folder, out, ids):
    font = ImageFont.truetype('DejaVuSans.ttf', 19)
    small = ImageFont.truetype('DejaVuSans.ttf', 15)
    cmd = ['ffmpeg','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
           '-s','960x336','-r','1','-i','-','-vf','fps=12','-c:v','libx264','-threads','2',
           '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    try:
        for seed in ids:
            case = folder / f'seed-{seed}'
            rows = list(map(json.loads, (case/'chunks.jsonl').read_bytes().splitlines()))
            for i, row in enumerate(rows):
                step = row['start']
                with np.load(case/f'input-{step:04d}.npz',allow_pickle=False) as inputs:
                    images = [inputs['head'], *inputs['wrists']]
                img = Image.new('RGB', (960,336), '#101c29')
                draw = ImageDraw.Draw(img)
                route = ' + '.join(row['route'])
                draw.text((14,10), f'DRAWER   /   {seed}      STEP   {step:03}      INPUT   {i+1} / {len(rows)}',font=font)
                draw.text((608,10),route.upper(),font=font,fill='#58e3bc' if len(row['route'])>1 else '#bbccdc')
                for j, frame in enumerate(images):
                    assert frame.shape==(240,320,3)
                    img.paste(Image.fromarray(frame), (320*j,40))
                for j, text in enumerate(['Head','Left wrist','Right wrist']):
                    draw.text((320*j+14,284),text,font=small,fill='#87e1ca')
                draw.text((14,308),'One second per policy input   /   Original observations   /   Time between frames varies',font=small)
                proc.stdin.write(img.tobytes())
                count += 1
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(out)
    return count


def export(source, cohort, work):
    dest = work/'evidence'
    dest.mkdir(parents=True, exist_ok=True)
    bank = read(cohort)
    folder = source/(TAG+'-'+bank['protocol'])/'formal/A'
    prev = source/(BASE+'-'+bank['protocol'])/'formal/A'
    summary = read(folder/'summary.json')
    assert summary['n']==summary['success']==len(set(bank['seeds']))==192
    assert summary['language_protocol']==bank['sha256']
    records = []
    batches = set()
    for p in folder.glob('batches-g*.jsonl'):
        for row in map(json.loads,p.read_bytes().splitlines()):
            for req in row['requests']:
                assert req['numerical_width']==16
                batches.add((req['seed'],req['noise_seed'],tuple(req['prompt_route'])))
    with ZipFile(dest/'formal-A-192.zip','w') as z:
        for seed in bank['seeds']:
            case = folder / f'seed-{seed}'
            res = read(case/'result.json')
            ini = read(case/'initial.json')
            assert ini['seed']==res['seed']==seed and Path(ini.pop('checkpoint')).name==TAG
            assert res['native_success'] and res['language_protocol']==bank['sha256']
            assert res['goal']==bank['by_seed'][str(seed)]['text'] and res['recording']=='policy-inputs'
            events = read(case/'slot-events.json')
            chunks = list(map(json.loads,(case/'chunks.jsonl').read_bytes().splitlines()))
            assert len(chunks)==res['calls'] and chunks[-1]['end']==res['steps']
            names = [case/'chunks.jsonl',case/'initial.png',case/'final.png',case/'scorer.npz']
            put(z,case.name+'/initial.json',ini)
            put(z,case.name+'/result.json',res)
            put(z,case.name+'/slot-events.json',events)
            for call,c in enumerate(chunks,1):
                t = c['start']
                assert t==(0 if call==1 else chunks[call-2]['end'])
                assert 0<c['end']-t<=50
                key = f"{bank['task']}:{seed}:{call}"
                noise = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')%(2**63-1)
                assert c['noise_seed']==noise and (seed,noise,tuple(c['route'])) in batches
                p = case/f'input-{t:04d}.npz'
                with np.load(p,allow_pickle=False) as a:
                    assert set(a.files)=={'head','model_head','wrists','state','actions'}
                    assert a['actions'].shape==(50,14) and np.isfinite(a['actions']).all() and a['state'].shape==(14,)
                names.append(p)
            for pattern in ('veto-*.npy','pre-retreat-*.npy'):
                names.extend(sorted(case.glob(pattern)))
            for p in names:
                put(z,case.name+'/'+p.name,p.read_bytes())
            with np.load(case/'scorer.npz') as a, np.load(prev/case.name/'scorer.npz') as b:
                x = a['step_xyz_tcp_grip_qpos']
                assert x.shape==(res['steps'],29)
                assert np.array_equal(x[:135] if seed==892 else x,b['step_xyz_tcp_grip_qpos'][:135] if seed==892 else b['step_xyz_tcp_grip_qpos'])
            records.append(dict(seed=seed,steps=res['steps'],calls=len(chunks),success=res['native_success'],
                routes=[k for k in ROUTES if any(k in c['route'] for c in chunks)],spans=events.get('spans',[])))
        put(z,'episodes.json',records)
    with ZipFile(dest/'formal-A-192.zip') as z:
        assert z.testzip() is None
    recovery = [s['seed']for s in records if s['routes']]
    assert len(recovery)==20
    result = {'tag':TAG, 'cohort':bank['sha256'], 'n':len(records),
              'steps':sum(r['steps'] for r in records),'calls':sum(r['calls'] for r in records),
              'routes':{name:[r['seed'] for r in records if name in r['routes']]for name in ROUTES}}
    assert result['routes']['reopen']==[892]
    (dest/'episodes.json').write_text(json.dumps(records,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print('checked',result,flush=True)
    for name, ids in [('892',[892]),('recoveries',recovery),('all',[r['seed']for r in records])]:
        total = video(folder,dest/(name+'.mp4'),ids)
        assert total==sum(r['calls']for r in records if r['seed']in ids)
        print(name,total,flush=True)
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    export(*map(Path,sys.argv[1:]))
