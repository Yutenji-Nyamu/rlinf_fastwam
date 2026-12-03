# 两卡 microbatch 短测

2026-12-03：深圳物理5/6卡已完成microbatch 1/2/4/8各4次真实更新。**正式base采用每卡micro8、global batch 16、累积1**；历史acceptance显式保留micro1/累积8。正式仍为视觉＋语言 SFT，50k优化日程与FSDP精度沿原配方。

每项执行原 `SFTRunner` 的4次更新；microbatch 1/2/4/8对应每卡累积8/4/2/1次。排除第1次初始化影响，用第2–4次的两rank较慢耗时报告均值、中位数及 samples/s，同时保留每rank所有4步的 peak allocated/reserved。

| 每卡micro | 累积 | global batch | 更新2–4均值（秒） | 样本/秒 |
|---:|---:|---:|---:|---:|
| 1 | 8 | 16 | 4.672648 | 3.4242 |
| 2 | 4 | 16 | 2.083615 | 7.6790 |
| 4 | 2 | 16 | 1.129849 | 14.1612 |
| 8 | 1 | 16 | 0.640315 | 24.9877 |

micro8的更新2–4耗时约为0.663708 / 0.639329 / 0.617908秒；均值0.640314882秒。两rank峰值如下（GiB按1024³字节换算）：

| 指标 | rank0 | rank1 |
|---|---:|---:|
| allocated字节 | 40,865,760,768 | 40,866,186,752 |
| allocated GiB | 38.0592 | 38.0596 |
| reserved字节 | 71,533,854,720 | 70,707,576,832 |
| reserved GiB | 66.6211 | 65.8516 |

实际loader、梯度累积、同步计时与原loss落盘路径已审阅；micro1/2/4日志分别有64/32/16次两rank SFT forward，与4次global16更新对应。完整证据口径见[13运行与恢复记录](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/13_OPERATION_AND_RECOVERY.md)。

`VisualSftBenchmarkWorker` 只在原 `super().run_training()` 前后同步CUDA、计时、记录峰值；不另写更新循环。新增模块放入隔离runtime，原worker文件不改。原 `check_progress` L39–61 使用 `is_save_enabled = save_interval > 0` 最终门控，故 `save_interval=-1` 连第4步也不保存。正式 checkpoint、resume、50k日程不受影响。

同步文件：`acceptance_driver.py`、`launch_sft.sh`、`benchmark_entry.py`、`summarize_benchmark.py`、`config/sidney_visual_benchmark.yaml`，并将 `visual_sft_benchmark_worker.py` **复制为** `$RUNTIME/rlinf/workers/sft/visual_sft_benchmark_worker.py`。不需要重跑已验收的 runtime patch。

服务器CPU准备（不创建Ray/GPU）：

```bash
export SFT_TRAINING="$TRAINING"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$TRAINING/acceptance_driver.py" --help
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$RUNTIME" "$PY" -B - <<'PY'
from hydra import compose, initialize_config_dir
from rlinf.utils.runner_utils import check_progress
from rlinf.workers.sft.visual_sft_benchmark_worker import VisualSftBenchmarkWorker
from rlinf.runners.sft_runner import SFTRunner
import os
with initialize_config_dir(version_base='1.1', config_dir=os.environ['SFT_TRAINING']+'/config'):
    cfg = compose(config_name='sidney_visual_benchmark')
assert cfg.runner.max_steps == 4 and cfg.actor.global_batch_size == 16
assert cfg.data.train_data_paths.endswith('/a2b-clean100/marked')
assert all(check_progress(s, 4, -1, -1, 1.0)[1] is False for s in range(1, 5))
print('benchmark imports/compose/no-save: OK')
PY
```

GPU短测：外层维护者先交接卡5、6，再按项启动；下面以microbatch1为例。每项不同receipt/namespace，4次更新后走已验收的同job namespace清理，失败同样清理；默认1200秒超时。每项结束后先读 outcome 和 memory 再决定下一项。

```bash
export SFT_MICROBATCH=1
export SFT_RECEIPT_DIR="$TRAINING/runs/micro1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
bash "$TRAINING/launch_sft.sh" sidney_visual_benchmark VisualSteeringSftBenchmarkMicro1
CUDA_VISIBLE_DEVICES='' "$PY" -B "$TRAINING/summarize_benchmark.py" "$SFT_RECEIPT_DIR"
```

输出为receipt下的 `benchmark/rank{0,1}.jsonl`、`benchmark-summary.json`、`resolved.yaml`、`outcome.json`。计时覆盖数据读取、原forward/backward、optimizer、梯度同步；模型加载、Ray启动与清理不计入训练步耗时。显存统计为本进程PyTorch分配/缓存峰值；现场总GPU占用由外层维护者核对。
