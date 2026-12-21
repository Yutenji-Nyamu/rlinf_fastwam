"""Exercise the writer on archived rollouts. Sources opened read-only, output goes elsewhere."""
from pathlib import Path
import hashlib
import numpy as np
import os
import shutil
import tempfile
import time
import statistics
import subprocess
import json
import sys
import record142 as rec


def inspect(folder,meta):
    args=['/usr/bin/ffprobe','-v','error','-count_frames','-select_streams','v:0',
          '-show_entries','stream=codec_name,pix_fmt,width,height,nb_read_frames,avg_frame_rate',
          '-of','json',str(folder/'review142.mp4')]
    video=json.loads(subprocess.check_output(args))['streams'][0]
    assert int(video['nb_read_frames'])==meta['frames']
    assert video['codec_name']=='h264' and video['pix_fmt']=='yuv420p'
    assert (video['width'],video['height'])==(rec.WIDTH,rec.HEIGHT)
    return video


def fingerprint(folder):
    h=hashlib.sha256()
    for p in sorted(folder.iterdir()):
        if p.suffix in ('.npz','.json','.jsonl','.png'):
            h.update(p.read_bytes())
    return h.digest()


def terminal_fixture(case,out):
    """Use input frames as a known fixture because the old logs saved no terminal wrists."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dst=Path(tmp)
        for f in [case/'chunks.jsonl',case/'initial.json',case/'scorer.npz',*case.glob('input-*.npz')]:
            shutil.copyfile(f,dst/f.name)
        with np.load(case/'input-0000.npz')as data:
            images=[data['head'],*data['wrists']]
        views={key:dict(rgb=value) for key,value in zip(('head','left_wrist','right_wrist'),images)}
        result=rec.load(case/'result.json')
        rec.finish(dst/'result.json',dict(views=views),rec.write_json,result)
        assert rec.load(dst/'result.json')==rec.load(case/'result.json')
        with np.load(dst/'terminal142.npz')as term:
            assert np.array_equal(term['head'],images[0])
            assert np.array_equal(term['wrists'],np.stack(images[1:]))
        meta=rec.load(dst/'review142.json')
        assert meta['terminal_wrists']
        inspect(dst,meta)
        return dict(source='known RGB input fixture',terminal_channels_equal=3,original_verdict_unchanged=True)


def test(gar,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sel=gar/'guided-selection'
    labels={r['budget']:r['label'] for r in rec.load(sel/'candidates.json') if r['step']==44000}
    checks=[]
    for k,seed in [(4,61),(4,553),(0,1258),(1,1519),(2,1176),(3,1008),(3,563),(4,1873)]:
        case=sel/'rollouts'/labels[k]/'formal/A'/f'seed-{seed}'
        dst=out/f'k{k}-seed-{seed}'
        before=fingerprint(case)
        report=rec.export(case,dst=dst)
        result=rec.load(case/'result.json')
        if seed==61:
            terminal=terminal_fixture(case,out)
        assert report['native_success']==result['native_success'] and report['steps']==result['steps']
        chunks=list(map(json.loads,(case/'chunks.jsonl').read_bytes().splitlines()))[-result['calls']:]
        assert report['actual_rgb_steps']==[c['start'] for c in chunks]+[result['steps']]
        with np.load(dst/'executed142.npz') as traces,np.load(case/'scorer.npz') as truth:
            ref=truth['step_xyz_tcp_grip_qpos']
            assert np.array_equal(traces['object_xyz'],ref[:,1:4])
            assert np.array_equal(traces['drawer_xyz'],ref[:,4:7])
            assert np.array_equal(traces['qpos_target14'],ref[:,15:])
            assert np.array_equal(traces['grip'],ref[:,13:15])
            assert np.array_equal(traces['left_tcp_xyz'],ref[:,7:10])
            assert np.array_equal(traces['right_tcp_xyz'],ref[:,10:13])
            for c in chunks:
                a,b=c['start'],c['end']
                with np.load(case/f'input-{a:04}.npz')as data:
                    assert np.array_equal(data['actions'][:b-a],traces['issued14'][a:b])
                for mark in c['gar']['goals']:
                    t=a+mark['slot']-1
                    offset=mark['offset']
                    j=slice(offset,offset+len(mark['values']))
                    if t>=b:
                        continue
                    assert traces['known14'][t,j].all()
                    assert np.array_equal(traces['guide14'][t,j],mark['values'])
        assert fingerprint(case)==before
        video=inspect(dst,report)
        checks.append(dict(k=k,**{key:report[key]for key in
                      ('seed','steps','calls','native_success','frames','video_bytes','video_seconds')}))
    # Verify that only the result publication changes, without touching the worker's observation loop.
    path=out/'episode119.py'
    original=(gar.parents[2]/'inference/size_eval_episode.py').read_text()
    path.write_text(original)
    rec.attach(path)
    rec.attach(path)
    src=path.read_text()
    assert src[:src.index('        from record142 import')]==original[:original.index('        save(self.out/name,dict')]
    assert src.count('self.observe(')==original.count('self.observe(')
    checks_total=dict(archive='guided-44k historical',cases=checks,codec=video['codec_name'],
                      writer_fixture=terminal,
                      dimensions=[video['width'],video['height']],pixel_format=video['pix_fmt'],
                      readable=len(checks),source_unchanged=len(checks),extra_observations=0,
                      actions=sum(x['steps'] for x in checks),
                      calls=sum(x['calls'] for x in checks),
                      median_seconds=statistics.median(x['video_seconds'] for x in checks))
    rec.write_json(out/'report.json',checks_total)
    print('VIDEOS142',json.dumps(checks_total),flush=True)


def inventory(root,decode=False):
    """Read-only audit after a complete matrix. Fast path checks every size and timeline."""
    specs=rec.load(root/'candidates-all.json')
    groups=[]
    seen=None
    for spec in specs:
        folder=root/'rollouts'/spec['label']/'formal/A'
        cases=sorted(folder.glob('seed-*'))
        seeds={int(case.name[5:])for case in cases}
        if seen is None:
            seen=seeds
        assert seen==seeds and len(cases)==len(seeds)==192
        group=dict(label=spec['label'],cases=len(cases),actions=0,calls=0,video_bytes=0,
                   success=0,frames=0)
        for case in cases:
            res=rec.load(case/'result.json')
            meta=rec.load(case/'review142.json')
            assert all(meta[k]==res[k] for k in ('steps','calls','seed','native_success'))
            assert meta['seed']==int(case.name[5:]) and meta['terminal_wrists']
            assert meta['frames']==len(meta['frame_steps']) and meta['frame_steps'][-1]==[res['steps']]*2
            assert (case/'review142.mp4').stat().st_size==meta['video_bytes']>0
            assert all((case/f).stat().st_size>0 for f in ('terminal142.npz','executed142.npz','scorer.npz'))
            assert meta['actual_rgb_steps']==sorted(int(f.stem[6:])for f in case.glob('input-*.npz'))+[res['steps']]
            assert len(meta['actual_rgb_steps'])==res['calls']+1
            if decode:
                inspect(case,meta)
            group['actions']+=res['steps']
            group['success']+=int(res['native_success'])
            for k in ('calls','video_bytes','frames'):
                group[k]+=meta[k]
        groups.append(group)
    return dict(groups=groups,total=sum(g['cases']for g in groups),decoded=decode)


if __name__=='__main__':
    if sys.argv[1]=='--summary':
        print(json.dumps(inventory(Path(sys.argv[2]),'--decode' in sys.argv)))
    else:
        test(*map(Path,sys.argv[1:]))
