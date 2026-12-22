# 一步 GAR 48k · 固定版本、下载与复现

[本轮结论](97_review147.md) · [里程碑](93_milestone146.md) · [环境、权重、加速与还原命令](95_runtime146.md) · [本轮校验值](release147.json)

## 根据用途选择

|想做什么|文件|内容|
|---|---|---|
|看 19 次救回|[GAR-19-rescues.zip](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-48k-20261222/GAR-19-rescues.zip)|解压打开 index.html，19 个主相机双栏 MP4、逐目标 JSON、中文说明和校验表|
|分析 48k 自主|[48000-guided-k0.zip](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-48k-20261222/48000-guided-k0.zip)|192 局，成功 184，54,724 个动作|
|分析 48k 反应式|[48000-reactive.zip](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-48k-20261222/48000-reactive.zip)|同批 192 局，成功 186，53,908 个动作，含复查与目标|
|恢复训推代码|[GAR-48k-source.zip](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-48k-20261222/GAR-48k-source.zip)|243 份部署源码和 6 份配置或校验文件，共 249 份|
|连同处理后的数据索引恢复|[GAR-48k-runtime-252.zip](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=reproduction%2Fgar143-one-261222)|同一套 249 份文件，附三份数据索引。与 108 条示范一同公开|
|加载模型|[48k 推理权重](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar143-one-48000)|需要训练使用的原始基座，见[配方](runtime146/recipe146.json)|
|重建数据集|[108 条示范](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files)|50 条正常、39 条既有恢复、19 条新增恢复，合计 20,068 个训练起点|
|检查所有评测|[完整 19 组](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar143-one-261222)|19 份 ZIP、index.json、README.md，合计 11,617,592,259 字节，21 份文件全部回读校验|

## 243 份源码以后怎样找回来

[固定提交 6208f137](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/6208f137beef523aa66892cb4bec6a457384d1f8/docs/rpent_robotwin_pi05/visual_steering_20261202/gar) 固定了当时的文件内容。[带附件的版本](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar-48k-20261222) 指向同一提交。以后改主线文件不会自动改这次提交或这些附件。复现时按提交号和包校验值定位。

[索引](runtime146/sources.json)记录每个部署文件从仓库何处取、以哪种行尾还原、最终 SHA-256 应是多少。226 份复用当时仓库中已有源码，另 17 份补入 runtime146。242 份与当时部署文件逐字节相同，一份队列脚本把两个本机路径改为环境变量。源码包以这个可移植版本为准。

本轮从固定提交单独取出 Git 文件，在空目录运行[还原脚本](restore146.py)，不读取现场部署目录。6 份辅助材料是 3 份配置与 3 份评测环境校验或设定。另加的 3 份索引分别为评测进度参考 eval142clock.npz、192 初景清单 cabinet-train-origin192-v1.json 和训练窗口 windows.json。将两套输出独立打包，再解压逐文件比对，249 个共有文件完全相同。两种 ZIP 都需要另行准备基座、权重、示范、仿真资产和依赖环境。

## 19 组怎样对应

每组 192 局。guided-k0 为自主，k1 到 k4 是每次最多 1 到 4 点，reactive 由函数按现场决定。legacy-planner 为旧规划对照。文件名前缀是训练步数。

|权重|自主|反应式|1 点|2 点|3 点|4 点|旧规划|
|---|---:|---:|---:|---:|---:|---:|---:|
|48k|184|186|179|175|179|182|—|
|45k|177|184|180|178|181|179|—|
|50k|180|185|184|178|180|176|176|

共 3,648 局、1,060,997 个动作。每包 `formal/A/seed-*` 中，`input-*.npz` 为观测与模型输出，`executed142.npz` 为实际控制和状态，`terminal142.npz` 为终局图，`review142.mp4` 及同名 JSON 为录像与时刻表。反应式另有 `reaction.jsonl` 和重算前的 `proposal-*.npy`。原始归档保留实际采样的画面。

## 复算案例与视频

[原始对照处理](case146.py)按同一权重、同一初景配对。[相机与投影](material147.py)读取原始选择目录的模型头图、最后一帧和实际运动学。[双栏影片](film147.py)在两幅图上标出手部和物品路径，只在反应式侧标出函数的目标。网页代码为 [site147.py](site147.py) 和 [viewer147.html](viewer147.html)。网页的关键帧从 MP4 读取，原视频每一帧对应的动作编号保存在同名 JSON 的 frames 数组。横向对比以步数为准，影像以采集时刻为准。

有原始评测目录、投影依赖和第 146 轮的 WORK 目录时，可按以下顺序重建。先设置 GAR_FONT 指向中文字体，GAR_FFMPEG 指向可编码 H.264 的 ffmpeg。WORK 所需数据按[上轮方法](95_runtime146.md)生成。

```bash
python material147.py "$SELECTION" "$TMP/heads147.zip"
python film147.py "$WORK" "$TMP" "$SITE" all
python site147.py "$SITE" "$TMP"
```

单独看救回视频只需解压现成的 19 例包。
