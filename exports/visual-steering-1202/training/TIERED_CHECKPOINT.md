# 快盘原生保存、慢盘按保留内容归档

本改动只切存档位置与后台归档，沿用原两rank完整checkpoint格式和loader。未改训练步数、优化器或GPU排期。默认关闭；一次试用由按job决策文件开启。

## 当前证据与选择

- 当前动作专家完整断点 **55.270 GB**：推理权重16.574 GB＋两份续训分片17.955／20.741 GB。准确尺寸见 `private/dec9-storage-layers.out`；此前全参数83 GB结果属于不同更新范围。
- 旧主存异步方案已重载匹配，但 capture 49.64秒、后台写盘并刷盘624.15秒；500步周期673.79秒，对照原生473.83秒，因此不启用。[原回执](../public/size-host-checkpoint.json)
- 新方案先由**原生saver直接向Data写完整断点并fsync**，再发布complete；Data2归档在独立CPU进程中执行。每1000步归档完整断点，中间500步只归档推理权重及policy。快盘保留latest＋最低500步均值loss对应的完整断点；缺loss或未归档点暂留。
- 小文件fixture检查旧路径重载、断电提交修复、归档断点续拷、latest/best、实际保留内容、trial后原生保留、容量与单归档器锁，**8项已在深圳Linux CPU通过**。真实55 GB快盘耗时和归档吞吐由下一次试用记录。

## 开一个真实断点的试用

整合以下5个源码文件：`size_tiered_checkpoint.py`、`size_worker.py`（仅存档段）、`size_checkpoint_setup.py`、`check_size_tiered_checkpoint.py`、`../ops/size_checkpoint_storage.py`。不需要替换原RLinf saver或runner。

```bash
B=/data/chenyiteng/deployment-20261202/visual-steering56
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B "$B/training/check_size_tiered_checkpoint.py"

CUDA_VISIBLE_DEVICES='' /usr/bin/python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, '/data/chenyiteng/deployment-20261202/visual-steering56/training')
from size_tiered_checkpoint import write_json
root = Path('/data2/chenyiteng/results/size-ranking-1207')
write_json(root/'checks/action-expert-raw-tiered-checkpoint.json', {
    'enabled': True, 'mode': 'trial',
    'hot': '/data/chenyiteng/models/size-ranking-1207/action-expert-raw',
    'archive_every': 1000, 'reserve_bytes': 8*1024**3,
})
PY
```

下一次既有 `size_train.py raw --steps 50000 --extend` 续训会读取该文件，并启动原存档后台入口。`trial`只把**下一个1000倍数**断点完整写Data，让同一真实断点同时测到完整归档；之前的中间500点和试用之后自动使用原生Data2保存。后续冷盘latest/best仍实体拷回Data，奇数500点仍硬链接保留推理权重后轮转完整旧档。已完成trial的后续重启也不会再次试存。

预检使用上一完整checkpoint的实际总字节（含两rank），至少再留 `max(reserve_bytes, checkpoint_bytes×10%)`；同一hot父目录的在写预约也扣除。容量不足会在进入原生保存collective前让全部rank走原Data2 saver。若写入或fsync途中失败，则不发布新complete，保留上个完整断点供原入口续训；失败原因写结果文件。

## 读取回执与真实重载

- 前台：`/data2/chenyiteng/results/size-ranking-1207/checks/action-expert-raw-tiered-checkpoint-result.json`。`saved=true`、`checkpoint`、`logical_checkpoint`、`receipt.save_seconds/bytes/files`来自实际保存；计时包含原生导出、两rank文件及Data刷盘。
- 后台：热根的 `archive-status.json`；冷job根的 `archive-index.json`；归档目录的 `archive-complete.json`和`archive-timing.json`。后者记录`seconds/retained_bytes/copied_this_attempt_bytes`。完整归档在`checkpoint-archives/`，中间推理归档在`evaluation-weights/`。
- 原续训路径仍是 `.../training/action-expert-raw/checkpoints/global_step_N/actor`。它指向已完成热断点；退热后指向完整归档或推理归档。**推理归档没有size_complete.json和optimizer分片**，原自动resume只选完整断点。旧普通目录断点照常读取。
- 验证真实重载时，下一次既有续训的 `resolved.yaml.runner.resume_dir` 应指向本次完整断点，原runner加载两rank训练状态后写出下一更新。小fixture和文件存在不能代替这一步。

采用依据：该真实断点可由原入口续训；快盘前台存档时间小于同一run近期原生中位数；后台累计归档能在下个归档周期前完成，并且Data可用量不持续下降。若本次是奇数500点，只实测了16.57 GB归档；完整55.27 GB归档仍需在1000倍数处记录，不能用小归档代表它。

通过后把同一决策文件的 `mode` 改为 `enabled`，下一次正常续训持续采用；回退将 `enabled` 改为 `false`。已有归档器会把已提交的归档工作做完，并继续兼容原生冷盘保留。训练和归档状态都不按RAM线程存活判断。

## 每100／500／1000步的写入成本

下表是**动作专家55.27 GB完整断点**的字节账。假设每1000步保一个完整历史点，其余保存点仅保推理权重；100步行是比较方案，当前仍为500步。秒数用近期原生存档增量中位73.2秒估算，快盘新实测完成后替换。

| 保存间隔 | 每1000步快盘完整写入 | Data2长期归档 | 旧原生存档时间／1000步 | 覆盖0.856秒训练步所需归档吞吐 |
|---:|---:|---:|---:|---:|
| 100 | 552.70 GB | 204.44 GB | 732秒 | 238.8 MB/s |
| 500（当前） | 110.54 GB | 71.84 GB | 146.4秒 | 83.9 MB/s |
| 1000 | 55.27 GB | 55.27 GB | 73.2秒 | 64.6 MB/s |

500步方案相对当前“都先向Data2写完整”的110.54 GB，每1000步少写 **38.70 GB（35.0%）**。20k新增更新的长期归档约1.31 TiB。把间隔改到1000还会改变可选推理权重的时间分辨率，本实现保留500。

提示训练另计：已测8／16／32行断点约0.33／0.62／1.21 MB，每100步保存中位21–23毫秒；继续使用原轻量保存路径。

## 失败与并发处理

独立归档器用同一个`rotation.lock`串行化；新进程等待旧归档器释放锁。每个文件先复制临时名、fsync后改名，再提交进度；断电重试跳过已提交文件，重写未完成的当前文件。全部内容到齐后原子发布归档目录／索引，才允许退热。训练不等待Data2复制；快盘容量预检失败时走原生Data2保存。

只退休本job有完整所有权标记且已有归档的热目录；旧冷盘点沿原action-expert范围和500／1000策略处理。latest、best及未归档数据均不因容量不足删除。
