# 仿真录像和 GAR 数据的公开备份

[主索引](README.md) · [原始训练与评测](99_archive147.md) · [重抓增补](101_policy148.md)

本项目的 ModelScope 研究材料按用户约定默认公开。2026 年 12 月 22 日将以下两个早期设为私有的数据集改为公开。匿名访问数据集信息均返回 HTTP 200，公开标记均为 5。未登录时可读取录像目录和新增重抓 ZIP。上传分卷与完成核验是两件事。

## RT2 与 Dojo

[数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RT2-Dojo-Evaluation-Backup-261222) · [按目录找录像](https://www.modelscope.cn/datasets/yutenjiNyamu/RT2-Dojo-Evaluation-Backup-261222/resolve/master/GUIDE.md) · [已发布文件](https://www.modelscope.cn/datasets/yutenjiNyamu/RT2-Dojo-Evaluation-Backup-261222/files)

|目录|原始视频文件数|配套记录|分卷计划|
|---|---:|---|---:|
|robotwin/solver-135|1,472|46 个任务，去噪 1、5、10 步对照，实际执行 10 步方案|5|
|robotwin/FQL-teacher-shadow|32|教师对照|1|
|robotwin/natural50|3,079|自然执行视频和动作配对|9|
|robotwin/signals|1,568|去噪信号、观测和调用记录|29|
|robotwin/noise|1,604|初始噪声对照、动作和控制器记录|10|
|robotwin/policy|13,056|历史策略录像和控制记录|25|
|dojo/views|37,353|12,451 组三机位录像，含短测和重试|54|
|dojo/scores|0|469 份运行结果|1|

共 58,164 个视频文件，134 个 ZIP。视频数量按文件统计，同一局可能有三个机位。去噪实验只在 41 个任务保留了 episodes.json，完整录像和可用于汇总得分的样本应分开使用。

前三组已回读。其余大批量分卷在后台续传，分卷关闭后按字节数和 SHA-256 回读。首次归档和新补录分开记账。下载时同一系列保留原目录，避免只按种子合并。三个新增目录分别在核完本系列所有卷后写入 index.json。全部核验后统一写入 all-verified148.json。

## GAR

[108 条示范与 19 组评测](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221)保留原始示范、窗口文件、训练和评测复现材料。48k 的原始数据与本轮增补分目录存放。

[新增重抓起点 12 例](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/supplements/regrasp-12-148.zip)共 3,101,992 字节。匿名下载后与上传前的 SHA-256 相同，见[回执](publicbank148.json)。每个 NPZ 含 3 张同步 RGB、1 个状态、50 步教师目标和任务文本。解压后保留 bank148.json，样本移入同级 bank148 子目录即可供新加载器读取。
