# 182 · 选择 GAR 170 的两个版本

[百步训练](183_horizon174.md) · [九组视频与指标](184_follow174.md) · [恢复函数](185_recovery174.md) · [全量曲线、点数和服从性](measure174.json) · [档案摘要](archive174.json)

## 应该拿哪一个

|版本|normal|fast|careful|lift_high|合计|最近 500 步训练损失|
|---|---:|---:|---:|---:|---:|---:|
|90k|187|187|187|175|736|0.000582|
|[93k 快速](93k174.json)|185|188|184|182|739|**0.000452**|
|[100k 综合](100k174.json)|183|185|185|187|**740**|0.000492|

同一组 192 个初景重复测四种风格，均为 CFG 1。按合计选 100k，高抬 187 局。只看本轮快速则选 93k，成功 188 局，中位 229 步。旧 [79k 快速](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar-style-fast-79k-20261224) 仍保留，189 局、中位 205 步。

### 点数、服从和步数要分开判断

- 12 个可比组共 14,244 次最终选用的请求，14,177 次没有动作目标。反应式只在需要时给点。这里能回答四种风格谁在任务上做得好。比较固定 1、2、3、4 点需要另有同初景同配置的记录。
- 三份权重每份复算 93 组，共 1,320 份输出。六关节目标误差的组间中位数分别为 0.431°、0.408°、0.384°。抓取响应最接近 100% 的是 90k，握把和搬运最接近的是 100k。细看[逐阶段结果](184_follow174.md)。
- 200 个存档按各自最近 500 步训练损失比较。最近一万步均值比前一万步低 5.68%，最后五千步只低 1.00%，最后一千步反升 5.38%。最后三份候选在相同设置下只差 4 次成功。后段仍有变化，收益已经收窄。本轮保留 100k 预算，优先验证新训练方法。

## 两套里程碑怎么拿

|资产|入口与核对|
|---|---|
|93k|[模型及配套文件](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar170-style-93000) · [版本卡](93k174.json) · 11 组闭环和共享 follow 合卷|
|100k|[模型及配套文件](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar170-style-100000) · [版本卡](100k174.json) · 4 组闭环和共享 follow 合卷|
|基座和祖先|[原单任务 50k 动作专家](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar117-raw-50000)，版本卡还记录冻结主干和父权重摘要|
|训练数据|[恢复入口和全部 59 卷索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F166) · [还原程序](restore166.py) · 498 条完整轨迹，116,079 个有效起点|
|评测|[19 个闭环分卷、follow 合卷、说明和索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar173-dec25) · 匿名回读 22/22，约 10.93 GiB。含 90k 的 4 组、逐步指令与状态、分段录像、目标及决策|
|复现|[固定源码和环境包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar170-93k-100k-complete-20261225) · [当时部署增量](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar170-restart-100k-20261224) · [正式训练配置](165_train170.md)|
|对照材料|[九组连续三栏模型视频与源数据](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar170-follow-nine-20261225) · [追加恢复数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F173-diagnosis)|

两份权重的初始数据、运行环境、处理、训练、推理、评测代码完全相同。用一个共用源码包与两个独立的版本卡固定对应关系。包内 base79k 留存基础协议与环境，runtime170 是运行覆盖层，project 对应公开提交 `00a3105aa9bb5833f8bc986d498aedd2aa4942f5`。training 存实际解析配置、优化器和包版本，records 存曲线、案例和分卷摘要。外层校验表逐一验证 1,685 个文件，GitHub 发布后再次核对整包 SHA-256。

`GAR-170-93k-100k-source.zip` · `e7aaa212f77af35c08431a08948059229076af1b11bb1f60159c83276d235595`

原始数据与结果可按版本卡和文件摘要独立还原，工作分支继续更新时按固定提交与发行版定位。完整实验细节见[19 组成绩](177_results173.md)及[案例索引](cases173.json)。
