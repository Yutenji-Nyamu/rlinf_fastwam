# 12-05 采集慢尾与跨任务补位

## 查到的机制

旧 `parallel_natural_collection.py` 每次只向两个线程池提交一个任务的64局，必须等自然采集整波完成、该任务恢复整波完成，才进入下一任务。线程池会在本任务内补位，并非每完成一例都不补；真正的空等发生在任务慢尾。5／6卡还按列表奇偶预分配，快卡不能拿慢卡队列里的尚未启动条目。

`done.json` 每例结束就写；根 `progress.json` 原来等完整任务两波结束才刷新。恢复中的自然失败本已有一份done，需等该例最多三次恢复结束才改变状态。因此“完成总数55分钟不变”不等同于55分钟没有执行，但确有逐任务屏障造成空槽。

恢复先启动仿真并重放真实动作前缀，随后保持环境等待教师代码（现有默认上限600秒）；每次恢复总上限1500秒，最多三次。代码生成、重放和恢复执行均可能形成慢尾。恢复使用原生几何动作程序，不再调用π0.5；不能依据恢复阶段低policy batch或低显存，直接增加VLA并行。

源码入口：

- `inference/parallel_natural_collection.py`：调度、逐例回执、共享策略服务。
- `inference/natural_failure_pipeline.py`：每例最多三次恢复与超时，完成写done。
- `inference/behavior_recovery_smoke.py`：重放→快照→等待教师→执行程序。
- `ops/before_sft_data.py`：现有owner的15小时单次运行及失败续跑。

现场进程具体处于生成／重放／执行哪个阶段，需要结合服务器日志判断；以上是源码已证机制，不把静态源码分析冒充现场卡死诊断。

## 本次改动

采用两个跨任务阶段，继续使用原单例采集器、成功判据、恢复教师、模型档位和动作预算：

```text
全50任务待自然采集 → 同一待办队列 → 每卡最多16环境
全部自然采集结束 → 真实待恢复失败队列 → 每卡最多10环境
```

两阶段不叠加环境。哪个GPU槽空出来，就从同一个跨任务队列拿下一条，保持该卡原并发上限；不预先把整个列表奇偶分卡。某任务的一条慢例仍在执行时，其他空槽可以开始后续任务。只有整个阶段最后的少数条目会形成不可避免的全局慢尾。

每例结果返回就刷新根进度。初始化原生拒绝造成的seed变更也逐例持久化，避免新的长队列跨越原owner的15小时续跑边界后忘记已接受的seed。已有自然成功、恢复成功及已经完成的失败回执继续复用，不重采。

已有33条成功恢复及展示样例可用，故本次选择先补齐自然采集，再统一恢复。没有为保持每任务早出恢复而继续保留任务屏障。

## 安全交接

修改磁盘文件不会让运行中的Python coordinator实时换函数。`ops/switch_global_collection_1205.py` 沿现有drain方式：

1. 核本人UID、精确coordinator命令与进程start_ticks，以及物理5／6卡、自然16／恢复10配置。
2. 只对coordinator发SIGSTOP，停止补位；已经运行的健康子进程继续完成。
3. 等该子树中的单例采集／恢复／环境进程全部退出，保存新调度模式，再终止该旧coordinator及其剩余服务。
4. 由既有owner的续跑循环启动新coordinator。超过排空预算则恢复旧coordinator，不杀健康单例。

排空预算为现有三次恢复上限加清理余量，不改变单例动作／恢复预算。完成回执位于 `results/global-collection-transition-1205.json`。新coordinator写 `natural-rollouts/parallel-runtime/scheduler.json`，必须核到新PID和 `global_natural_then_recovery` 后才报告生效。

## 验证交接

本地只维护源码；服务器执行：

```bash
cd /data/chenyiteng/deployment-20261202/visual-steering56
python -m pytest inference/test_parallel_natural_collection.py -q
python -m py_compile inference/parallel_natural_collection.py ops/switch_global_collection_1205.py
/usr/bin/python3 -uB ops/switch_global_collection_1205.py
```

四项CPU测试覆盖：另一任务在慢例未完成时补位；每卡上限与自然／恢复阶段分离；单例异常不堵整个队列；原生reset后seed变更能返回进度。测试使用真实调度函数，替换的仅是单例执行边界。

随后现场只需确认新PID／模式、同时运行的任务名跨任务、单例完成后补位持续，以及done／恢复状态继续推进。该文写入时源码已准备，尚未由本子任务执行服务器部署或验证；具体结果由主任务回执补充。
