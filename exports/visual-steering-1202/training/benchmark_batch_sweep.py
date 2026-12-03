"""Four-update throughput probes on the existing 5/6 SFT slot, with GPU activity."""
import csv,datetime,json,os,statistics,subprocess,time
from pathlib import Path
from summarize_benchmark import summarize


def main():
    base=Path(__file__).resolve().parents[1]
    root=base/'training/runs/global-batch-1203'
    root.mkdir(parents=True,exist_ok=True)
    assert not (root/'sweep-summary.json').exists(), 'This sweep already ran'
    results=[]
    for batch in (16,32,64,128):
        if batch==128 and results[-1]['samples_per_second'] <= results[-2]['samples_per_second']:
            break
        receipt=root/f'batch{batch}'
        receipt.mkdir()
        env=dict(os.environ,SFT_GLOBAL_BATCH=str(batch),SFT_MICROBATCH=str(batch//2),
                 SFT_RECEIPT_DIR=str(receipt),SFT_TIMEOUT_SECONDS='1200')
        with (receipt/'gpu.csv').open('w') as output:
            monitor=subprocess.Popen(['nvidia-smi','-i','5,6',
                '--query-gpu=timestamp,index,memory.used,utilization.gpu,utilization.memory,power.draw',
                '--format=csv,noheader,nounits','-lms','200'],stdout=output,stderr=subprocess.DEVNULL)
            try:
                run=subprocess.run(['bash',str(base/'training/launch_sft.sh'),'sidney_visual_benchmark',
                    f'VisualSteeringSftBatch{batch}Probe1203'],cwd=base/'rlinf',env=env)
            finally:
                monitor.terminate();monitor.wait(timeout=10)
        outcome_path=receipt/'outcome.json'
        outcome=json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
        if run.returncode or not outcome.get('cleanup_completed'):
            results.append(dict(global_batch_size=batch,failed=True,returncode=run.returncode,outcome=outcome))
            break
        summary=summarize(receipt)
        updates={rank:[json.loads(line) for line in (receipt/f'benchmark/rank{rank}.jsonl').read_text().splitlines()]
                 for rank in (0,1)}
        intervals=[(min(updates[r][i]['started_wall'] for r in (0,1)),
                    max(updates[r][i]['finished_wall'] for r in (0,1))) for i in (1,2,3)]
        samples=[]
        for row in csv.reader((receipt/'gpu.csv').read_text().splitlines()):
            if len(row)!=6:continue
            try:
                at=datetime.datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').timestamp()
                samples.append(dict(time=at,gpu=int(row[1]),memory_mib=float(row[2]),
                    utilization_gpu=float(row[3]),utilization_memory=float(row[4]),power_w=float(row[5])))
            except ValueError:continue
        summary['gpu_activity']={}
        for gpu in (5,6):
            all_rows=[v for v in samples if v['gpu']==gpu]
            steady=[v for v in all_rows if any(start<=v['time']<=end for start,end in intervals)]
            summary['gpu_activity'][str(gpu)]=dict(samples_during_updates_2_to_4=len(steady),
                mean_gpu_utilization=statistics.mean(v['utilization_gpu'] for v in steady) if steady else None,
                mean_memory_utilization=statistics.mean(v['utilization_memory'] for v in steady) if steady else None,
                mean_power_w=statistics.mean(v['power_w'] for v in steady) if steady else None,
                peak_nvidia_smi_memory_mib=max((v['memory_mib'] for v in all_rows),default=None))
        summary['receipt']=str(receipt)
        summary['activity_definition']='nvidia-smi device activity sampled every 200ms, matched to updates 2-4; not FLOP utilization'
        (receipt/'batch-summary.json').write_text(json.dumps(summary,indent=2))
        results.append(summary)
        (root/'progress.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(summary),flush=True)
    report=dict(time=time.time(),results=results,formal_global_batch_unchanged=16,
        dataset='/data/chenyiteng/datasets/visual-steering-20261202/a2b-clean100/marked',
        measured_steps_per_setting=4)
    (root/'sweep-summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
