"""Inspect frozen-base prompt checkpoint shapes and update sizes on CPU."""
import json
from pathlib import Path
import torch
from size_runtime import B, OUT

def main():
    result={}
    for length in (8,16,32):
        root=OUT/f"training/prompt-task-{length}/checkpoints"
        paths={int(p.parent.name.split("_")[-1]):p for p in root.glob("global_step_*/size_prompt.pt")}
        latest=max(paths)
        report={}
        for n in sorted({100,500,1000,5000,latest-100,latest}&set(paths)):
            payload=torch.load(paths[n],weights_only=True,map_location="cpu")
            assert payload["order"]==["task"]
            values={}
            for name,width in (("vision",2048),("action",1024)):
                t=payload["task"][name]
                assert t.shape==(length,width) and t.dtype==torch.float32 and torch.isfinite(t).all()
                row={"shape":list(t.shape),"tensor_rms":t.square().mean().sqrt().item()}
                if n==latest and n-100 in paths:
                    earlier=torch.load(paths[n-100],weights_only=True,map_location="cpu")["task"][name]
                    row["relative_100_update_l2"]=(torch.linalg.vector_norm(t-earlier)/torch.linalg.vector_norm(earlier)).item()
                values[name]=row
            report[n]=values
        result[length]=report
    (B/"results/size-prompt-numerics.json").write_text(json.dumps(result,indent=2))
    print({k:v[max(v)] for k,v in result.items()})
if __name__=="__main__":
    main()
