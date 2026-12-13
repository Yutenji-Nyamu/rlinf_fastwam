"""Add the selected drawer task adapter to the existing public policy archive."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
import torch
from modelscope.hub.api import HubApi, ModelScopeConfig
from modelscope_archive import B, BRANCH, HUB, OWNER, digest, write

REPO = OWNER + "/SidneyXie-pi05_robotwin-backup"
SUB = "prompts/put_object_cabinet/slot1-256-adamw-step50000"
GIT = "https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202"
SHA = "8a9e0a2ada9d052d9cf79ac13892299ebbe5e30c287ed64df56b0d6128d70a6a"


def read(path):
    return json.loads(path.read_bytes())


def prepare(stage):
    sys.path.insert(0, str(B / "training"))
    from size_prompts import _read
    from size_runtime import EVALUATION
    run = EVALUATION / "cabinet-slot1-final-cabinet-train-origin192-v1/formal/A"
    selected = read(B / "size-ranking-1207/cabinet-priority/slot1-selected.json")
    src = Path(selected["parents"]["task"])
    score = read(run / "summary.json")
    bank = read(B / "public/cabinet-train-origin192-v1.json")
    assert selected["role"] == "final" and str(src) == score["checkpoint"]
    assert score["language_protocol"] == bank["sha256"] and bank["task"] == "put_object_cabinet"
    outcomes = {}
    for seed in bank["seeds"]:
        ep = run / f"seed-{seed}"
        a, r = read(ep / "initial.json"), read(ep / "result.json")
        assert a["checkpoint"] == str(src) and a["task"] == bank["task"] and a["limit"] == 700
        assert r["seed"] == seed == a["seed"] and a["goal"] == bank["by_seed"][str(seed)]["text"]
        assert not r["interventions"] and r["language_protocol"] == bank["sha256"]
        assert a.get("noise_panel", 1) == r.get("noise_panel", 1) == 1
        outcomes[str(seed)] = r["native_success"]
    assert len(outcomes) == score["n"] == 192 and sum(outcomes.values()) == score["success"] == 173
    meta = read(src / "size_policy.json")
    assert Path(meta["base_model"]).name == "sidney-pi05-robotwin-e49e2ab"
    meta["base_model"] = "native"
    assert meta == dict(kind="prompt", base_model="native", step=50000, stage="task", rows=256)
    folder = stage / SUB
    write(folder / "size_policy.json", meta)
    target = folder / "size_prompt.pt"
    shutil.copyfile(src / target.name, target)
    assert digest(target) == SHA
    data = _read(target)
    assert data["order"] == ["task"] and set(data) == {"order", "task"}
    assert sum(v.numel() for v in data["task"].values()) == 786432
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in data["task"].values())
    write(folder / "evaluation.json", dict(task=bank["task"], protocol=bank["protocol"],
          cohort_sha256=bank["sha256"], noise_panel=1, interventions=0, n=192, success=173,
          sha256=SHA, bytes=target.stat().st_size, step=50000, parameters=786432, episodes=outcomes))
    (folder / "README.md").write_text(f"""# 放物品进抽屉 · 槽 1 整任务提示

本项目在 [SidneyXie 的多任务 π0.5](https://huggingface.co/SidneyXie/pi05_robotwin) 上训练。
基座权重及归一化文件保存在本仓库根目录，沿用原作者署名与许可。本目录只含推理所需的任务提示和元数据。
使用 RoboTwin put_object_cabinet 的 50 条 clean 示教原图及整任务指令。冻结基座，AdamW 训练 50,000 步，双端各 256 行，合计 786,432 个 FP32 参数。
固定的 [192 个场景与指令]({GIT}/public/cabinet-train-origin192-v1.json) 中 173 局原生成功，包含 34 个示教种子。每局最多 700 步。无子任务切换，无 RPent。逐局结果见 evaluation.json。

[基座转换及推理环境]({BRANCH}/environment/RUN.md) · [提示加载器]({GIT}/training/size_prompts.py) · [评测入口]({GIT}/inference/size_eval_episode.py)

按推理分支说明转换原始基座。在该分支根目录用下列命令验证一次前向。size_policy.json 中的 native 指向本地转换目录。

```bash
python tools/replay_input.py --native-model /path/to/native --policy-weights /path/to/mirror/{SUB}/size_prompt.pt
```

size_prompt.pt 的 SHA-256 为 `{SHA}`。
""", encoding="utf8")


def main():
    assert ModelScopeConfig.get_user_info()[0] == OWNER
    api = HubApi(endpoint=HUB)
    url = f"{HUB}/models/{REPO}"
    http = requests.Session()
    http.trust_env = False
    def fetch(name):
        response = http.get(url + "/resolve/master/" + name, timeout=90, headers={"Cache-Control": "no-cache"})
        response.raise_for_status()
        return response.content
    with TemporaryDirectory(dir=B / "size-ranking-1207/cabinet-priority") as tmp:
        stage = Path(tmp)
        prepare(stage)
        files = {p.name: digest(p) for p in (stage / SUB).iterdir()}
        assert set(files) == {"size_prompt.pt", "size_policy.json", "evaluation.json", "README.md"}
        card = fetch("README.md").decode("utf8")
        if SUB not in card:
            assert "SidneyXie" in card
            (stage / "README.md").write_text(card.rstrip() + f"\n\n## Drawer policy\n\n- [put_object_cabinet · slot 1 · AdamW 256 · step 50000]({url}/files?path={SUB}) · 173/192, frozen training-origin cohort.\n",encoding="utf8")
        print("ready", SUB, files, flush=True)
        api.upload_folder(repo_id=REPO, repo_type="model", folder_path=tmp, max_workers=3,
                          commit_message="Back up drawer task prompt at 50000 steps and 192 paired outcomes")
        for key, sha in files.items():
            assert hashlib.sha256(fetch(SUB + "/" + key)).hexdigest() == sha, key
        assert SUB in fetch("README.md").decode("utf8")
        print("public", json.dumps(dict(repo=REPO, path=SUB, files=files, success=173, n=192,
              weight_bytes=(stage / SUB / "size_prompt.pt").stat().st_size)),flush=True)


if __name__ == "__main__":
    main()
