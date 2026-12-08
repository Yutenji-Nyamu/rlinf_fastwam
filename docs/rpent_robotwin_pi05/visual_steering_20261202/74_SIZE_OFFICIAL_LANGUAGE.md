# 尺寸排序的官方示教与配对评测

单任务四路训练沿用固定版本的官方 Aloha-AgileX clean 50 条。原指令、双臂动作、时序和种子均按已有数据读取。训练种子为 0、2 至 50，共 23,170 个动作窗口起点。两种评测共享 384000–384095 的 96 个独立初景。机器人、场景、相机、动作定义沿用已验证配置，三个相机进入模型时都缩放到 224。已有 90 对同帧图像在模型分辨率下的平均绝对差为 0.143/255。[官方数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset/blocks_ranking_size) · [相机对齐记录](../../../exports/visual-steering-1202/public/size-clean-camera-match.json)

## 训练中实际读到的 33 种语言

逐条对过官方生成器、原始任务语句、物体段落和动作臂。50/50 条原句均能由本局官方 seen 模板产生。13 条明确写手臂，实际操作臂全部一致。全部示教按小、中、大依次处理。另有 3 种说法、共 5 条明确要求先操作大块，与实际动作相反。另 4 条含顺序词，可解释为最终布局。保留原文并记录差异，终局排序仍按官方成功函数评分。[50 条逐条结果](../../../exports/visual-steering-1202/public/size-language-audit.json) · [官方任务](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/blocks_ranking_size.py)

## 正式评测

12 月 7 日我们在尺寸排序入口写入单句，首次提交为 2b2eecac，96 局配对从 0c876bcd 开始。这句出现在官方训练集的 4 条示教。SidneyXie 的模型卡给出了 LeRobot 评测入口，这个固定句来自我们的本地实现。RoboTwin 官方为每个场景填入物体与动作臂，再在指定句库中选句，当前 demo_clean 配置指定 seen。采用同一分布，并把随机结果写成固定的种子与句子对应表，使各模型收到一致输入。[官方 clean 配置](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/env_cfg/task_config/demo_clean.yml) · [官方评测代码](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/script/eval_policy.py) · [作者模型卡](https://huggingface.co/SidneyXie/pi05_robotwin)

96 局共抽出 36 个模板、49 种填好物体和手臂的句子，其中 52 局的完整措辞曾在这 50 条示教出现。RNG 在离线生成表时独立使用。推理只拿到本局文字，原图模式、纠正提示、回放首帧与成败回执都登记同一句。旧固定句成绩 72/96 和 66/96 保存在原目录。[冻结的 96 句对应表](../../../exports/visual-steering-1202/public/size-instructions-clean-seen-v2.json) · [生成入口](../../../exports/visual-steering-1202/ops/size_instruction_protocol.py)

四个最新目标为 30k 的模型都训练结束后，先跑原基座裸跑和 RPent 各 96 场，再跑四个专家的两种条件，共 960 次执行。完整评测先登记，随后整理成功与恢复数据，数据轮结束后 GPU 交回瓶子 GRPO。槽 2–4 等用户看数据、loss 和成绩再选。[队列](../../../exports/visual-steering-1202/ops/size_experiment_queue.py) · [终局汇总](../../../exports/visual-steering-1202/ops/size_after_feedback.py)

## 公开包里的字节

原始 SidneyXie 权重的公开下载支持 Range，响应为 HTTP 206，文件本体 9,354,050,752 字节，SHA-256 与作者版本一致。项目上传了 12 个文件，魔搭还自动列出 74 字节的 configuration.json。页面上的小配置可以和主权重分别打开。[主权重](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/resolve/master/model.safetensors) · [公开读取记录](../../../exports/visual-steering-1202/public/size-public-inventory.json)

TianxingChen 的同一任务 ZIP 为 887,903,544 字节。分段包共 10,448,193,921 字节，为 11.77 倍。原图版 4.986 GB，标记版 5.442 GB，标签约 20 MB，其余约 0.23 MB。官方相机是 HDF5 中的 320×240 JPEG，我们分别内嵌两份 640×480 三相机 PNG、状态和动作，两份都可独立离线训练。150 段只索引这 50 条轨迹。第 0 条首帧按既有官方转换重建后，头相机与包内原图逐像素一致。[HF 官方目录](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/5f2a035dcbdfda8977ad5a0f10a92893c2cc5edf/dataset/blocks_ranking_size) · [分段包](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks)
