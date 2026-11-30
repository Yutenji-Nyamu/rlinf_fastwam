"""Make the paired physics comparison from collected, process-local receipts."""
import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def describe(values):
    return {"n": len(values), "median": median(values), "max": max(values)}


def summarize(study, trace, cost):
    result={"regular_round":cost, "cases":{}, "paired_to_32":{}, "traces":{}}
    modes=("threads32","threads16","repeat32")
    for mode in modes:
        if mode not in study["cases"]: continue
        case=study["cases"][mode]
        times={}
        for g, d in case["gpu"].items():
            times[g]={"wall_s":d["wall_s"],"action_s":d["act_s"],"reset_s":d["reset_s"],
                      "physics_by_fixed_shard_s":[v["physics_and_control"]["physics_step"] for v in d["replay_shards"]]}
        setup=[row for g in (5,6) for row in study["trial_settings"].get(f"g{g}-{mode}",[])]
        limits = {k: sorted({p.get(k) for p in setup},key=str) for k in (
            "/plugins/carb.tasking.plugin/threadCount","/plugins/omni.tbb.globalcontrol/maxThreadCount","/persistent/physics/numThreads","pxr","openblas")}
        result["cases"][mode]=dict(timing=times,critical_wall_s=max(row["wall_s"] for row in times.values()),
            workers_read=len(setup),settings=limits,closed_loop={k:case["closed_loop"][k] for k in ("n","success","bottles")},
            fixed_replay={k:case["fixed_replay"][k] for k in ("n","success","bottles")})
        if mode=="threads32":continue
        pairs=[study["pairs"][f"{g}-{mode}"] for g in (5,6) if f"{g}-{mode}" in study["pairs"]]
        if len(pairs)!=2:continue
        images=[p["images"] for p in pairs]
        result["paired_to_32"][mode]=dict(fixed_trials=sum(p["fixed_n"] for p in pairs),
             identical_fixed=sum(p["same_fixed"] for p in pairs),
             pose_samples=sum(p["pose_mm"]["n"] for p in pairs),max_pose_mm=max(p["pose_mm"]["max"] for p in pairs),
             max_angle_deg=max(p["pose_deg"]["max"] for p in pairs),
             max_initial_state_diff=max(x["state_max"] for x in images),
             pixel_diff=[describe(sum([x["rgb"][i] for x in images],[])) for i in range(3)],
             action_rms_deg=describe(sum([x["arm_deg"] for x in images],[])))
    # Kernel overlap is measured inside the marked process' time windows. Sister workers are outside the trace.
    if trace.get("steps"):
        keys=("steps","wall_ms","kernel_union_ms","copy_union_ms","gpu_union_ms","clipped_kernel_events","categories","top_kernel_ms","top_api_ms")
        result["traces"]["kineto"]={k:trace[k] for k in keys if k in trace}
    result["traces"]["tracy_capture_bytes"]=trace.get("tracy_files",{}).get("action.tracy",0)
    for key, item in study.get("cpu_profiles",{}).items():
        if not key.endswith("-repeat32"):continue
        samples=item["command_wall_and_main_cpu_s"]
        result["traces"][key]=dict(wall_s=sum(x[0] for x in samples),main_cpu_s=sum(x[1] for x in samples),
              functions=[{k:v[k] for k in ("file","func","calls","inclusive_s","own_s")} for v in item["inclusive"] if any(name in v["func"] for name in
                  ("fetch_results","simulate","_on_usd_changed","_on_objects_changed","get_end_effector_real_val"))])
    return result


def report(d):
    rows=d["cases"];p=d["paired_to_32"]["threads16"]
    a,b=(rows[k]["critical_wall_s"] for k in ("threads32","threads16"))
    q=d["regular_round"];cost=q["parts_s"]
    notes=["# Dojo 丢瓶子 · 物理步进与仿真线程",
        f"每卡四个仿真进程，每个带八个场景。两个卡同时运行，一批墙钟取较慢卡。Kit 和 TBB 工作线程上限从 32 改为 16，实测 {a:.1f} → {b:.1f} 秒，差 {a-b:.1f} 秒（{100*(1-b/a):.2f}%）。正式训练继续用 32。两种设置各测一批，配对重放逐局动作；附加的 32 线程复测还开了性能采样。",
        f"当前已对齐的普通轮 {', '.join(map(str,q['rounds']))} 平均 {q['mean_wall_s']/60:.2f} 分钟，物理步进 {cost['physics']/60:.2f} 分钟（{100*cost['physics']/q['mean_wall_s']:.0f}%）。Dojo 向仿真器写入目标，推进接触、碰撞和关节动力学，取回结果，再更新场景。实现显式要求 GPU 物理；CPU 仍负责提交、等待和处理位姿变化。每个动作有 10 个物理小步，700 个动作乘每轮两批，最长路径约 14,000 个物理小步。[Dojo 环境](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/base_env.py) · [GPU 开关定义](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html) · [PhysX 异步求解和结果回收](https://nvidia-omniverse.github.io/PhysX/physx/5.7.0/docs/Threading.html)",
        "## 相同布局、动作和固定模型的比较",
        "| 工作线程上限 | 5 卡整批 | 6 卡整批 | 各固定分片的物理步进范围 | 32 局固定动作成功 | 另 32 局模型闭环成功 |\n|---|---:|---:|---:|---:|---:|"]
    table=[]
    for m,x in rows.items():
        tm=x["timing"]
        times=[v for a in tm.values() for v in a["physics_by_fixed_shard_s"]]
        name={"threads32":"32","threads16":"16","repeat32":"32 复测，带剖析"}[m]
        table.append(f"| {name} | {tm['5']['wall_s']:.1f} 秒 | {tm['6']['wall_s']:.1f} 秒 | {min(times):.1f}–{max(times):.1f} 秒 | {x['fixed_replay']['success']}/32 | {x['closed_loop']['success']}/32 |")
    notes[-1]+="\n"+"\n".join(table)
    notes.append(f"两个线程设置都读回了 8 个工作进程的生效配置。物理工作线程保持 8，PXR 和 OpenBLAS 保持 32。固定动作回放里，{p['identical_fixed']}/{p['fixed_trials']} 局入桶时刻、成败和结束步相同；{p['pose_samples']} 次比对的瓶子位置最大差 {p['max_pose_mm']:.3g} 毫米。模型首个动作块使用相同噪声和相同状态，头、左腕、右腕三图平均像素差的布局中位数依次为 {'、'.join(format(x['median'],'.2f') for x in p['pixel_diff'])}（0–255），12 个关节动作均方根差的中位数为 {p['action_rms_deg']['median']:.2f}°。闭环成功率的单批波动应和重复运行一起看。[官方线程设置](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html#cpu-thread-count-optimizations)")
    notes.append("## 求解、等待与控制")
    t=d["traces"].get("kineto")
    if t:
        kernels="、".join(f"{k}（{ms:.1f} 毫秒）" for k,ms,_ in t["top_kernel_ms"][:2])
        note=f"5 卡一个分片取 {t['steps']} 个小步的 CPU 时间窗口，共 {t['wall_ms']:.0f} 毫秒。窗口内本进程记录到 {t['clipped_kernel_events']:,} 段 CUDA kernel 活动，合并重叠的 kernel 和显存搬运后占 {t['gpu_union_ms']:.0f} 毫秒（{100*t['gpu_union_ms']/t['wall_ms']:.1f}%）。耗时前列的核为 {kernels}，在算关节与接触约束。其余时间包含主线程工作、调度和等待，也可能有同卡另外三个进程的 GPU 工作。这份局部时间线无法再把这三类耗时精确拆开。"
        if d["traces"]["tracy_capture_bytes"]:note+="6 卡另存了 Tracy 原始捕获。"
        notes.append(note+"[NVIDIA Tracy 使用说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)")
    else:notes.append("当前归档的 CUDA 时间线未给出可解析的小步窗口，GPU 核执行与 CPU 等待占比待补。")
    native=d["traces"].get("tracy_zones")
    if native:
        span=native["fetch_span"]; wait=native["wait"]; sync=native["render_transforms"]
        notes.append(f"6 卡另一个分片的 Tracy 捕获中，取执行动作后段最后 {span['count']} 个完整回收。它们分布在 {native['end_s']-native['start_s']:.2f} 秒内，原生 C++ 同一线程先等物理求解完成，再把物体的新位姿同步到场景。回收累计 {span['total_ms']/1000:.3f} 秒，等待占 {wait['total_ms']/1000:.3f} 秒，位姿同步占 {sync['total_ms']/1000:.3f} 秒（回收的 {100*sync['total_ms']/span['total_ms']:.0f}%）。同步内部包含写 USD 场景、解析属性变化和通知监听器；场景更新会在模型没有取图的物理步发生。Tracy 测原生墙钟，Kineto 测另一进程的 CUDA 活动，两份数据各用各的分母。[NVIDIA 剖析工具说明](https://github.com/NVIDIA/omniperf/blob/main/dev/docs/profiling-guide.md)")
        notes.append("物理段下一项短测可只停写速度字段。原部署记录里位置和速度都逐步写回 USD。NVIDIA 提供独立的 `/physics/updateVelocitiesToUsd` 开关，允许相机继续得到位置，物理求解器仍计算速度。现有任务直接按瓶子位置和姿态判分；A/B 应先核对资产、重置和控制器的速度读取路径，再对照相同动作下的位置、三相机、投瓶与墙钟。上述位姿同步总耗时含多个字段和回调，速度字段的实际收益待测。[Omni Physics 速度写回说明](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/ux/source/omni.physx.ui/docs/dev_guide/sim_management.html)")
    for key,entry in d["traces"].items():
        if not key.endswith("-repeat32"):continue
        f=entry["functions"]
        fetch=sum(x["inclusive_s"] for x in f if "fetch_results" in x["func"])
        notify=sum(x["inclusive_s"] for x in f if x["func"]=="_on_usd_changed")
        notes.append(f"{key[1]} 卡取 5 次控制动作，50 次物理回收调用累计 {fetch:.3f} 秒，同一采样中 USD 变化回调累计 {notify:.3f} 秒。回调可能嵌在结果回收调用内，读图时应分别看各行。")
    notes.append(f"**可用的现成开关。** 同步 RLinf 可用环境与策略流水线把模型推理藏在仿真后面。这里推理仅占 {cost['inference']:.0f} 秒/轮，理想上限约 {100*cost['inference']/q['mean_wall_s']:.1f}%；现有单卡原生服务还按一个批次接收动作，要保证两个流水段的独立复位、分组与数据顺序。Isaac 的 Fabric 位姿同步曾使 200 步短回放明显变快，但同动作下有瓶子偏移 15.5 厘米。PhysX 求解器的迭代次数会改变接触和抓持精度。正式基线保留当前物理设置。[RLinf 配置](https://rlinf.readthedocs.io/en/latest/rst_source/reference/configuration.html) · [PhysX 性能实践](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/BestPractices.html) · [Dojo Fabric 实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_FAST_EVAL.md)")
    notes.append(f"**下一项优先复用 RoboScope-Kit 的控制状态补丁。** 五个控制动作触发 3,360 次夹爪读数，共约 0.29 秒。Dojo 张量接口默认使用 CPU，获取一个夹爪时仍会克隆整批关节张量，再深复制一行。现成补丁的 CPU 快路径直接创建独立 NumPy 副本，并在同一次双臂下发时只展开一次控制命令。固定提交的原补丁已经在保存的部署源码副本上通过 `git apply --check`。短测先确认关节张量设备，逐项核对双臂和夹爪的控制目标、瓶子位姿和入桶时刻，比较两批墙钟及控制耗时。整轮控制约 {cost['control']:.0f} 秒，这是整个控制段的上界。补丁尚未覆盖控制队列补缺和记录上次命令之间的重复读取；等首项实测后再看是否值得合并。[可复用补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch) · [Dojo 控制队列](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/control_manager.py) · [Isaac Lab 关节状态实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/assets/articulation/articulation_data.py)")
    return "\n\n".join(notes)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("receipts",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=summarize(read(args.receipts/"study-results.json"),read(args.receipts/"study-trace.json"),read(args.receipts/"learning.json")["current_cost"])
    native=args.receipts/"tracy-zones.json"
    if native.exists():
        result["traces"]["tracy_zones"]=read(native)
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/"physics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.output/"physics.md").write_text(report(result),encoding="utf-8")
