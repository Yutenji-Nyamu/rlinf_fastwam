"""Link only explicitly selected releases. Other checkpoints remain on the training server."""
PUBLIC="yutenjiNyamu/SidneyXie-pi05_robotwin-backup"
BLOCK="prompts/blocks_ranking_size/"
DRAWER="prompts/put_object_cabinet/"
PROMPTS={
    "07979f434c62":BLOCK+"rows32-step40000",
    "c11a65344539":BLOCK+"rows256-adamw-step50000",
    "8a9e0a2ada9d":DRAWER+"slot1-256-adamw-step50000",
}
SLOTS={
    "slot2-privileged-final-train-origin192-v1-A":BLOCK+"slot2-final",
    "cabinet-regrasp-early-cabinet-train-origin192-v1-A":DRAWER+"regrasp-256-adamw-step27000",
}

def location(name,rec):
    """Return release directory only for previously requested, published models."""
    if rec.get("base")==PUBLIC:
        return PUBLIC
    if rec.get("action_expert_step")==46000:
        return PUBLIC+"/experts/blocks_ranking_size/action-expert-step46000"
    folder=SLOTS.get(name) or PROMPTS.get(rec.get("sha256","")[:12])
    return PUBLIC+"/"+folder if folder else "server-only"

def classify(weights):
    for name,rec in weights.items():
        rec.pop("path",None)
        target=location(name,rec)
        rec["storage"]="server-only" if target=="server-only" else "modelscope"
        if rec["storage"]=="modelscope":
            rec["path"]=target
    return weights

def inventory():
    from paired_runs_archive import B,read
    return classify(read(B/"rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/archive-261214/evaluated-weights.json"))

def verify_published(weights,tree):
    assert "model.safetensors" in tree
    for name,rec in weights.items():
        link=location(name,rec)
        if link in ("server-only",PUBLIC):
            continue
        folder=link[len(PUBLIC)+1:]+"/"
        if "tables" in rec:
            assert folder+"size_slots.json" in tree
            for key,table in rec["tables"].items():
                if folder.startswith(DRAWER):
                    path=folder if key=="regrasp" else PROMPTS[table["sha256"][:12]]+"/"
                else:
                    path=folder+key+"/"
                assert tree[path+"size_prompt.pt"]["Sha256"]==table["sha256"]
        elif "sha256" in rec:
            assert tree[folder+"size_prompt.pt"]["Sha256"]==rec["sha256"]
        else:
            assert rec["action_expert_step"]==46000 and folder+"size_policy.json" in tree

if __name__=="__main__":
    from paired_runs_archive import remote
    verify_published(inventory(),remote(PUBLIC,"model"))
