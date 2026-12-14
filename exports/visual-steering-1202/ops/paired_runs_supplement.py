"""Historical screening and recovery attempts are supporting data, never extra benchmark trials."""
from paired_runs_archive import *
from paired_runs_traces import bundle

def extra_runs():
    for d in [*sorted(EV.glob("*/formal/A")),OUT/'evaluation/base/formal/A',OUT/'evaluation/base/formal/B',*sorted(OUT.glob('dev-*'))]:
        if not d.is_dir() or (d.parent.parent.parent==EV and (d/'summary.json').exists()):continue
        if d.parent==OUT:name=d.name
        elif d.parent.parent.parent==EV:
            if not d.parts[-3].endswith('official192-training-seen-v1'):continue
            name=d.parts[-3]+'-'+d.name
        else:name='before-96-'+d.name
        eps=[read(f) for f in d.glob('seed-*/result.json')]
        if eps:yield 'supplement',name,d,dict(n=len(eps),success=sum(int(t['native_success']) for t in eps),status='preliminary-records-only')

def collect_trials():
    target=STAGE/'supplement-evals'/'traces/supplement'
    rows=[bundle(x)for x in extra_runs()]
    put(target/'index.json',rows)
    (target/'README.md').write_text("""# 早期运行与中断批次

这里只按已落盘的 result.json 列存档。部分轨迹与后来的评测复用、部分尚未完成原计划，汇总由逐局记录重建。它们只供复盘，均不进入正式 37 组或开发集 4 组的汇总。
""",encoding='utf8')
    print('INDEX','extra',len(rows),sum(i['episodes']for i in rows),flush=True)

def collect_attempts():
    origin=[(Z/'regrasp-v1','drawer'),(OUT/'feedback','sorting'),(OUT/'teacher-comparison-1208','teacher'),(OUT/'stage-probes-1208','probe'),(OUT/'checks','checks')]
    files={}
    tab={}
    for folder,key in origin:
        stage=STAGE/'attempts'/'recovery-and-probes'
        stage.mkdir(parents=True,exist_ok=True)
        z=None
        bins=[]
        n=0
        try:
            for f in sorted(folder.rglob('*')):
                if f.is_symlink() or not f.is_file():continue
                name=f.relative_to(folder).as_posix()
                if '/pack-' in name or name.startswith('recovery/') or 'driver-identity' in name:continue
                if not (f.name in {
                    'entry.json','feedback.json','result.json','replay.json','case-plan.json','outcome.json','steps.jsonl','native-success.json',
                    'transfer-entry.json','episode.json','admitted.json','unreachable-slots.jsonl','failed-lifts.jsonl','stages.json',
                    'chosen.json','success.json','options.json','initial.json','metrics-0.json','metrics-1.json','results.json',
                    'rank-0.json','rank-1.json','selected.json','natural-label-summary.json','natural-stage-labels.json','placement-paths.jsonl',
                    'manifest.json','inputs.json','pool.json','ready.json','cases.json','retry-top.json','retry-gripcenter.json','retry-carry.json',
                    'recorded-placement-probe.json','summary.json','grasp-labels.json'} or
                    re.fullmatch(r'(?:feasibility-\d+\.json|step-\d+\.npz|(?:alarm-\d+|initial|final|handoff)\.png|(?:input-\d+|scorer)\.npz)',f.name)):continue
                if f.suffix=='.npz'and f.name.startswith('step-')and 'native_steps' not in f.parts:continue
                try:
                    if f.suffix=='.json':data=encode(read(f))
                    elif f.suffix=='.jsonl':data=b''.join(encode(json.loads(t))for t in f.read_bytes().splitlines()if t.strip())
                    else:data=f.read_bytes()
                except (ValueError,UnicodeError):
                    files.setdefault('omitted_invalid_or_private',[]).append([key,name])
                    continue
                if not z or z.fp.tell()>120<<20:
                    if z:z.close()
                    part=f'{key}-{len(bins):03d}.zip'
                    z=zipfile.ZipFile(stage/part,'w',zipfile.ZIP_DEFLATED,compresslevel=2)
                    bins.append(part)
                z.writestr(name,data)
                n+=1
                if f.suffix in ('.json','.jsonl')or (n%128)==0:tab.setdefault(key,[]).append([name,part])
        finally:
            if z:z.close()
        files[key]=dict(archives=bins,entries=n)
        print('PACK',key,n,len(bins),flush=True)
    put(stage/'index.json',files)
    put(stage/'lookup.json',tab)
    (stage/'README.md').write_text("""# 调试记录

抽屉重抓和方块重排的教师接手、回放、执行与失败诊断，另含性能验证的数值记录。按 lookup.json 找种子和尝试目录。同一次尝试的逐动作原始画面可能跨 ZIP，请合并解压同一系列。包含未达到原生成功判定的动作，不能整包当作正监督。已核准的训练池按主索引链接读取。
""",encoding='utf8')
    print('INDEX','support',sum(v['entries']for v in files.values()if isinstance(v,dict)),len(files.get('omitted_invalid_or_private',[])),flush=True)

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(collect_trials)
        b=pool.submit(collect_attempts)
        for part,job in [('supplement-evals',a),('attempts',b)]:
            job.result()
            publish(part,'dataset',workers=18)
