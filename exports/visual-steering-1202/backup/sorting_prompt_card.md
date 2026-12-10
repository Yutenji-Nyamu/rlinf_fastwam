# 排列积木 · 32 行任务软提示

本项目以冻结的 SidneyXie 多任务 π0.5 为基座，用 `blocks_ranking_size` 官方 50 条 clean 示教、23,170 帧，训练双端任务软提示。总 batch 为 32。这里保存正式评测使用的第 40,000 步推理权重。

- `size_prompt.pt` 含图文端 32 × 2,048 和动作端 32 × 1,024 两张 FP32 表，共 98,304 个数，文件为 395,141 字节。SHA-256 为 `07979f434c62a8a89ddf5ae964903246d8dfc76119609b83a50ae805f3c739ac`。
- `size_policy.json` 供策略服务定位基座。按运行说明在代码分支根目录启动，基座放在该目录下的 `native/`。
- `evaluation.json` 记录这份权重的 96 局正式裸评测和相同初景下的基座得分。新增成功 18 局，同时有 13 局只有基座成功，净增 5 局。

[推理分支与可复制命令](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/sidney-pi05-robotwin-inference-backup/environment/RUN.md#32-row-size-ranking-prompt) · [训练代码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/exports/visual-steering-1202/training) · [SidneyXie 原模型](https://huggingface.co/SidneyXie/pi05_robotwin/tree/e49e2ab6c11f07511573b67261bd129e88d0a416)
