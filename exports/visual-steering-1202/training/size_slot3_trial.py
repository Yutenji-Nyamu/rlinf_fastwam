"""Validate slot 3 at its real 2554-token width on both ranks before long SFT."""
import time
from types import SimpleNamespace
from size_slot3_jobs import FAST, PREVIOUS, read, save, prepare, apply_layout
from size_batch32_trial import launch, summarize


def validate():
    out=FAST/"capacity"/str(time.time_ns())
    (out/"shared").mkdir(parents=True)
    args=SimpleNamespace(output=out,checkpoint=None,prompt_length=None,warmup=2,steps=6,profile=False)
    perf=read(PREVIOUS/"performance-policy.json")
    mode=perf["slot2_attention_mode"]+"+slot3"
    def layout(m,layers,accelerated=True):
        return dict(micro=m,layers=layers,mlp_layers=perf["mlp_layers"],
                    slot2_attention_mode=mode if accelerated else None)
    original=layout(perf["micro"],perf["layers"])
    job,cfg=prepare("small",read(FAST/"selected.json"),original)
    rows={}
    def test(config,reference=None):
        layers=config["layers"]
        label=("fast" if config["slot2_attention_mode"] else "native")+f'-m{config["micro"]}-l{len(layers)}'
        path,fail=launch(args,apply_layout(cfg,config),len(layers),config["micro"],layers=layers,case_name=label)
        record=fail or summarize(path,reference or path)
        rows[label]=dict(record,layout=config)
        save(out/"results.json",rows)
        print(label,record.get("status"),record.get("median_update_s"),record.get("reserved_gib"),flush=True)
        return None if fail else path

    # First try the production double-slot layout unchanged. Adjust only activation retention on OOM.
    for micro,choices in [(16,[perf["layers"],[3,8,12,17],[5,11,17],[8,17],[17]]),
                          (8,[perf["layers"],[5,11,17]])]:
        candidate=None
        for layers in choices:
            candidate=test(layout(micro,layers))
            if candidate:break
        if not candidate:continue
        native=test(layout(micro,layers,False))
        if not native:
            # Some unfused intermediates require more space than the fused version.
            if layers!=[17]:
                native=test(layout(micro,[17],False))
            if not native:continue
        actual=summarize(candidate,native)
        rows[candidate.name].update(actual)
        save(out/"results.json",rows)
        exact=(actual["checked_loss_diffs"]==[0.,0.] and
               all(actual[k]["max_abs"]==0. and actual[k]["elements"]==2*256*3072 for k in ("gradient","update")))
        chosen=candidate if exact and actual["median_update_s"]<rows[native.name]["median_update_s"] else native
        save(FAST/"performance-policy.json",dict(**rows[chosen.name]["layout"],report=str(out/"results.json"),
             compared=[native.name,candidate.name],exact=exact,chosen=chosen.name,seconds=rows[chosen.name]["median_update_s"]))
        print("selection",chosen.name,"exact",exact,flush=True)
        return
    raise RuntimeError("No slot-3 comparison fit on both ranks")


if __name__=="__main__":
    validate()
