"""After all sorting data have outcomes, give GPUs 5/6 back to bottle GRPO and retain the human decision."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from statistics import mean

from size_runtime import B, OUT, EVALUATION, SORTING_STEPS, seen_label

STATE=B/"size-ranking-1207"
JOBS=("action-expert-raw","prompt-task-8","prompt-task-16","prompt-task-32")
DECISION="user_reviews_data_loss_and_success_before_choosing_one_sorting_prompt"


def read(p):
    return json.loads(p.read_bytes())


def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    os.replace(tmp,p)


def review():
    roster=read(OUT/"feedback"/f"sorting-{SORTING_STEPS}-sources.json")["labels"]
    if not {seen_label("base"),*(seen_label(f"{n}-step-{SORTING_STEPS}") for n in JOBS)}<=set(roster):
        raise ValueError("Expected all four completed experts in the feedback inventory")
    cases={}
    all_seeds=read(EVALUATION/"seeds-formal-sorting.json")["seeds"]
    if len(set(all_seeds))!=96:raise ValueError("Expected 96 paired layouts")
    for label in roster:
        folder=OUT/"feedback"/label
        done=read(folder/"round-complete.json")
        if done["handled"]!=done["unique"]:raise ValueError(f"Feedback still running for {label}")
        cases.update(read(folder/"progress.json")["results"])
    condition={}
    ends = [SORTING_STEPS - 1000, SORTING_STEPS - 500, SORTING_STEPS]
    for name in JOBS:
        folder=OUT/"training"/name
        if read(folder/f"checkpoints/global_step_{SORTING_STEPS}/size_complete.json")["step"]!=SORTING_STEPS:
            raise ValueError(f"Missing final checkpoint {name}")
        curve=read(folder/"fit-curve.json"); values=dict(curve["step_losses"])
        losses=[mean(values[i] for i in range(stop-499,stop+1)) for stop in ends]
        base=EVALUATION/seen_label(f"{name}-step-{SORTING_STEPS}")/"formal"
        scores={}
        for branch in ("A","B"):
            sm=read(base/branch/"summary.json")
            if sm["n"]!=96:raise ValueError(f"Incomplete {name}/{branch}")
            scores[branch]=sm["success"]
        condition[name]=dict(loss_500_windows_ending_at=ends,mean_losses=losses,n=96,
                             bare_success=scores["A"],rpent_success=scores["B"],
                             full_loss=str(folder/"fit-curve.json"),tail_plot=str(folder/"fit-curve.png"))
    pending={k:v for k,v in cases.items() if v not in ("natural_success","recovered","teacher_unsolved")}
    baseline={c:read(EVALUATION/seen_label("base")/"formal"/c/"summary.json")["success"] for c in ("A","B")}
    report=dict(variable_language_baseline=baseline,decision=DECISION,slots_2_to_4="await_user",experts=condition,feedback_groups=roster,
                outcomes=dict(Counter(cases.values())),review_needed=pending)
    save(OUT/"feedback/decision-review.json",report)
    text=["# 尺寸排序 · 选择下一阶段提示","",f"每项均为 {SORTING_STEPS:,} 步最终权重，裸跑与 RPent 使用同一批 96 个初景。","","| 专家 | "+" | ".join(f"{(n-500)/1000:g}–{n/1000:g}k loss" for n in ends)+" | 裸跑 | RPent |","|---|---:|---:|---:|---:|---:|"]
    text.append(f"| 原始基座 | — | — | — | {baseline['A']}/96 | {baseline['B']}/96 |")
    for n,row in condition.items():
        text.append("| "+n+" | "+" | ".join(f"{x:.6f}" for x in row["mean_losses"])+f" | {row['bare_success']}/96 | {row['rpent_success']}/96 |")
    text+=["","各组数据已登记，按物理执行去重。处理结果如下。","",*(f"- {k} · {v}" for k,v in report["outcomes"].items()),"",
           "每组目录的 pool.json 区分原图、标记和成功恢复，逐例未决项在 decision-review.json。等待用户看过数据、loss 和成功率后，从 8、16、32 行里选择一份排序提示。"]
    (OUT/"feedback/decision-review.md").write_text("\n".join(text)+"\n")
    return report


def handoff():
    from size_gpu_handoff import resume
    with (STATE/"sorting-review-handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (STATE/"sorting-review-handoff.json").is_file():
            return read(STATE/"sorting-review-handoff.json")
        if read(STATE/"queue.json")["stage"]!="sorting_complete":
            raise RuntimeError("Waiting for the active sorting queue to finish feedback")
        report=review()
        save(STATE/"complete.json",dict(complete=True,sorting_steps=SORTING_STEPS,experts=list(report["experts"]),
                                        feedback=str(OUT/"feedback/decision-review.json"),guidance="await_user"))
        receipt=resume()
        if receipt["state"]!="resumed":raise RuntimeError("Bottle GRPO owner did not resume")
        result=dict(state="grpo_resumed",checkpoint=receipt["checkpoint"],guidance="await_user",
                    review=str(OUT/"feedback/decision-review.md"))
        save(STATE/"sorting-review-handoff.json",result)
        return result


def follow():
    # The live owner was launched with the previous queue module. Wait for its exclusive
    # lock and reuse its receipts without interrupting either GPU or restarting training.
    with (STATE/"sorting-review-wait.lock").open("a") as watcher:
        fcntl.flock(watcher,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(STATE/"sorting-review-armed.json",dict(pid=os.getpid(),decision=DECISION,
             after=f"all_final_{SORTING_STEPS}_evaluations_and_feedback",next="resume_bottle_grpo",slots_2_to_4="await_user"))
        with (STATE/"owner.lock").open("a") as owner:
            fcntl.flock(owner,fcntl.LOCK_EX)
            return handoff()


if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("--follow-existing",action="store_true")
    print(follow() if args.parse_args().follow_existing else handoff(),flush=True)
