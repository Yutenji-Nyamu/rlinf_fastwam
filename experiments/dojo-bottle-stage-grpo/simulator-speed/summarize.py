"""Summarize paired replay, outcome and profiling data; omit raw images."""
import json
import statistics
from pathlib import Path
import numpy as np

def read(f):
    return json.loads(f.read_bytes()) if f.is_file() else None

def merged_duration(intervals):
    start=end=total=0.
    for a,b in sorted(intervals):
        if a>end:
            total+=end-start
            start,end=a,b
        elif b>end:
            end=b
    return total+end-start

def cuda_profile(path):
    if not path.exists(): return None
    events=read(path)["traceEvents"]
    spans=[(e['ts'],e['ts']+e['dur']) for e in events if e.get('name')=='dojo_native_physics_step' and e.get('ph')=='X']
    gpu=[e for e in events if e.get('cat','') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0]
    functions={}
    parts=[]
    for a,b in spans:
        for e in gpu:
            left=max(a,e['ts']); right=min(b,e['ts']+e['dur'])
            if right>left:
                parts.append((left,right))
                name=e['name']
                functions[name]=functions.get(name,0.)+(right-left)*1e-6
    return {"calls":len(spans),"physics_wall_s":merged_duration(spans)*1e-6,"gpu_union_s_inside":merged_duration(parts)*1e-6,
            "gpu_event_count":len(gpu),"recognized_physics_kernel_names":sum(
                any(tag in k.lower() for tag in ("physx","pxg","tgs","solveblock","artipropagate")) for k in functions),
            "top_kernel_names":[[k[:155],round(v,7)] for k,v in sorted(functions.items(),key=lambda x:-x[1])[:8]]}

def summarize(root):
    output={"cases":{},"comparisons":[]}
    vram_file=root/'vram.jsonl'
    readings=[json.loads(line) for line in vram_file.read_text().splitlines() if line.endswith('}')] if vram_file.is_file() else []
    all_results={}
    for gpu in (5,6):
        for count in (1,2):
            case=root/f'gpu{gpu}'/f'workers{count}'
            records=[read(case/f'part{i}'/'result.json') for i in range(count)]
            if not all(records):continue
            last=max((case/f'part{i}'/'result.json').stat().st_mtime for i in range(count))
            launch=(case/'active-renderer.json').stat().st_mtime
            times=[max(rec['chunks'][q]['wall_s'] for rec in records) for q in range(len(records[0]['chunks']))]
            a={'nproc':count,'gpu':gpu,'horizon':records[0]['spec']['steps'],'from_launch_to_result_s':last-launch,
               'reset_max_s':max(rec['reset_s'] for rec in records),'wall_s':max(rec['rollout_s'] for rec in records),
               'at_query_wall_s':times,'matched_prefix100_s':sum(times[:2]),
               'settings':records[0]['settings'],'all_requested_delivered':all(rec['requested']==rec['delivered'] for rec in records),
               'barrier_seen':count==1 or (case/'part0/q50.ready').exists()}
            def combined(field,q):
                return sum([rec['chunks'][q][field] for rec in records],[])
            a['last_counts']=combined('counts',-1)
            a['last_stages']=combined('stages',-1)
            a['last_success']=combined('success',-1)
            a['active_lane_actions']=sum(a['last_counts'])
            a['credit_counts']=[a['last_stages'].count(i) for i in range(5)]
            a['success_count']=sum(a['last_success'])
            if count == 2:
                overlap = 0.
                active_time = [0., 0.]
                for q, row in enumerate(records[0]["chunks"]):
                    spans = []
                    for i, rec in enumerate(records):
                        finished = (case/f"part{i}"/f"q{row['end']}.ready").stat().st_mtime
                        dur = rec["chunks"][q]["wall_s"]
                        spans.append((finished-dur,finished))
                        active_time[i] += dur
                    overlap += max(0., min(b for _,b in spans) - max(a for a,_ in spans))
                a["two_workers_active_overlap_s"] = overlap
                a["worker_action_s"] = active_time
                a["fraction_of_shorter_worker_overlapped"] = overlap/min(active_time)
            a['profile_s_max']={k:max(row['chunks'][-1]['profile'].get(k,0.) for row in records) for k in records[0]['chunks'][-1]['profile']}
            if count==1:
                box=case/'part0'
                a['cpu']=read(box/'python-profile.json'); a['bbox']=read(box/'bbox-pairs.json');a['cuda']=cuda_profile(box/'short-physics-trace.json')
                a['probe_errors']=[x.read_text()[:350] for x in box.glob('*error.txt')]
            cases=read(root/f'gpu{gpu}'/'cases.json') or []
            a['peak_card_MiB']=next((r['peak_device_MiB'] for r in cases if r['processes']==count),None)
            watched=[r['cards'].get(str(gpu)) for r in readings if launch<=r['time']<=last and str(gpu) in r['cards']]
            if watched:
                a['peak_card_MiB']=max([a['peak_card_MiB'] or 0,*watched])
                a['external_memory_samples']=len(watched)
            a['per_layout_stages']=[a['last_stages'][i:i+8] for i in range(0,32,8)]
            key=f'g{gpu}-{count}'
            output['cases'][key]=a
            all_results[key]=(case,records)
    comparisons=[('g5-1','g6-2'),('g6-1','g5-2'),('g5-1','g5-2'),('g6-1','g6-2')]
    for left,right in comparisons:
        if not all(k in all_results for k in (left,right)): continue
        roots=[];runs=[]
        for k in (left,right):
            p,records=all_results[k];roots.append(p);runs.append(records)
        n=min(len(rs[0]['chunks']) for rs in runs)-1
        comp={'baseline':left,'split':right,'horizon':runs[0][0]['chunks'][n]['end']}
        for k in ('layouts','prompts'):
            vals=[sum([r[k] for r in rs],[]) for rs in runs]; comp['same_'+k]=vals[0]==vals[1]
        for k in ('stages','success','counts'):
            vals=[sum([r['chunks'][n][k] for r in rs],[]) for rs in runs]
            comp['same_'+k]=sum(a==b for a,b in zip(*vals))
            comp['sum_'+k]=[sum(arr) for arr in vals]
        for name in ('states0','main_images0','wrist_images0','states100'):
            vals=[]
            for folder,rs in zip(roots,runs):
                arrays=[]
                for i in range(len(rs)):
                    with np.load(folder/f'part{i}/observations.npz') as f:
                        arrays.append(f[name] if name in f else np.array([]))
                vals.append(np.concatenate(arrays,axis=0))
            if vals[0].size and vals[0].shape==vals[1].shape:
                error=np.abs(vals[0].astype(float)-vals[1])
                comp[name]={'mae':float(error.mean()),'max':float(error.max())}
        output['comparisons'].append(comp)
    arms = {}
    for gpu, name in ((6, "one_by_32"), (5, "two_by_16")):
        directory = root/"closed"/f"gpu{gpu}"
        raw = read(directory/"result.json")
        if raw:
            arms[name] = raw
    if len(arms) == 2:
        one, two = arms.values()
        matched = [i for i in range(32) if one["layouts"][i] == two["layouts"][i]
                   and one["prompts"][i] == two["prompts"][i] and one["delivered"][i] == two["delivered"][i]]
        pairs = {k:0 for k in ("both_success","only_one","only_two","both_fail")}
        for i in matched:
            a, b = one["success"][i], two["success"][i]
            pairs[("both_success" if b else "only_one") if a else ("only_two" if b else "both_fail")] += 1
        c = {"paired_layouts_and_instructions":len(matched),"paired_results":pairs,"arms":{},
             "episodes":[{"slot":i,"same_layout_and_prompt":i in matched,
                          "one_by_32":{f:one["rows"][i][f] for f in ("layout","success","actions","bottles")},
                          "two_by_16":{f:two["rows"][i][f] for f in ("layout","success","actions","bottles")}}
                         for i in range(32)]}
        for k, raw in arms.items():
            g = 6 if k == "one_by_32" else 5
            box = root/"closed"/f"gpu{g}"
            spec = read(box/"spec.json")
            bottles = [r["bottles"] for r in raw["rows"]]
            c["arms"][k] = dict(episodes=len(raw["success"]),successes=sum(raw["success"]),
                mean_bottles=statistics.mean(bottles),stage_histogram=[bottles.count(i) for i in range(5)],
                lane_actions=sum(raw["steps"]),matched_successes=sum(raw["success"][i] for i in matched),
                matched_mean_bottles=statistics.mean(bottles[i] for i in matched) if matched else None,
                reset_s=raw["reset_s_after_model_load"],closed_loop_s=raw["closed_loop_s"],
                wall_from_start_s=(box/"result.json").stat().st_mtime-spec["time"],
                policy_s=sum(row["inference_s"] for row in raw["timeline"]),
                delivered_all_requested=raw["delivered"]==list(range(32)))
            monitor = root/"closed/vram.jsonl"
            if monitor.is_file():
                samples = [json.loads(line) for line in monitor.read_text().splitlines() if line.endswith("}")]
                peak = [x["cards"][str(g)] for x in samples if spec["time"] <= x["time"] <= (box/"result.json").stat().st_mtime and str(g) in x["cards"]]
                if peak:
                    c["arms"][k]["sampled_device_peak_MiB"] = max(peak)
        output["closed_policy"] = c
    return output

if __name__=='__main__':
    print(json.dumps(summarize(Path(__file__).resolve().parent),allow_nan=False))
