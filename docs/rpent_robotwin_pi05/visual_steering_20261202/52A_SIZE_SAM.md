# 尺寸排序的 SAM 实测

正式 harness 持续用 SAM 观察三块的位置。每次需要纠正时，agent 可选直接给抓点，或提供目标框并采用 SAM 的掩膜内点。两条路另存原始输入和实际采用的点。[工具分流验收](../../../exports/visual-steering-1202/public/size-callback-routing.json)

## 同一个 agent 的点和框

输入是 320×240 的未标头图。给在线使用的 GPT-6.1 Terra 中档同一条指令，请它在一份回答中给出最大块抓点与框。把框交给 Meta 的 SAM 2.1 Hiera Tiny，在掩膜里选离轮廓最远的点。评分时回看原图，用独立画出的物体可见轮廓检查落点。

| 6 个新调用的真实场景 | 命中物体 | 到物体边缘距离中位数 |
|---|---:|---:|
| agent 直接点 | 6/6 | 18.05 px |
| 同一份回答的框 → SAM 掩膜 → 内点 | 6/6 | 18.29 px |

6 个场景共 7 次模型请求，其中一次 75 秒超时，重试成功。这批干净初图里，两种方法都能把点落在积木内部。旧回合的另一组 12 张比较了当时实际发出的点和本次看图给的框，两组都命中 12/12，距边缘中位 17.09 和 17.80 px。图上的红环是原点，蓝十字是 SAM 内点，绿框线是人工复核的可见轮廓。

[逐局数据](../../../exports/visual-steering-1202/public/size-sam-results.json) · [12 张实图](../../../exports/visual-steering-1202/public/size-sam-direct-box.jpg) · [同 agent 配对调用](../../../exports/visual-steering-1202/ops/size_sam_agent_pair.py)

## 从一帧选点到持续观察

1. 开局从头图深度估计桌面，找桌面上方三块突起，用实测物理高度识别大小。也可以直接给出三个有名字的视觉框。每局保存初始块顶面颜色和侧边长度。
2. 每次检查，从当前 RGB 找与初始颜色相符的位置，让 SAM 根据框分割。用标定把当前深度转到世界坐标，取立方体顶部的 XY 中心，再用开局测得的半高估计实体中心 Z。模型一次编码头图，三块共享图像特征。
3. 遮挡时的易错例是机器人本体、相近颜色的两块、已经叠在一起的两块。检查顶面颜色与三块参考色、实际高度以及同一空间是否出现两个身份。无法确定时把该块记为未知。单纯缺观察不触发 agent。

整条观察链只接收头图、同帧深度、内参、外参。开发评估额外保存真实物体中心，单独与预测比对。

| 实际改动 | 用真实回放发现的问题和结果 |
|---|---|
| 第一版使用初始颜色寻找候选框 | 4 局的 426 次物体检查中只有 259 次可见。 |
| 重看上一位置并核验当前颜色，同时以顶面估计中心 | 同 4 局可见数升至 336；错把 3 处其他物体或投影当作该块。 |
| 加入桌面工作高度和物理重叠检查 | 原 4 局解决上述身份错误。在另外 4 局发现 18 次身份错误，集中在小块叠在中块上和两种相近的蓝色。 |
| 对照全部初始顶面颜色和物理尺寸，再次渲染复查 | 8 局 279 个时刻、837 次块检查中有 589 个可见点、568 个三维中心。1 次仍更接近另一块超过 2 cm，出现在 100057 第 275 步。最终版本的 8 局均参与了误差分析。 |

每 25 个动作取一次观测。一个 HTTP 请求含同帧三块，9 次真客户端调用的端到端耗时中位为 62.7 ms，冷启动后第一次为 592.3 ms。GPU 6 的一个共享模型处理多个独立回合，回合结束清理该局缓存。[实际 RPC 输入输出摘要](../../../exports/visual-steering-1202/public/size-sam-rpc.json) · [观测实现](../../../exports/visual-steering-1202/inference/size_block_vision.py)

## 正式运行

监视器持续用 SAM 观察三块积木。需要纠正时，agent 可以直接指定接触像素，或圈框请 SAM 返回可见物体掩码内部的点。每次记录直接点、框、可用的 SAM 候选、实际采用的方法及像素；掩码不可用时采用直接点。落点由 agent 结合当前指令给出。

RPent 的 SAM3 组件提供文本和单点接口。本次深圳 1 机没有运行中的 SAM3 服务和本地权重。实测使用 Meta 官方可接受像素框的 SAM2.1；源码固定在 `2b90b9f5ceec907a1c18123530e92e794ad901a4`，权重 SHA256 为 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`。[官方代码与图像预测器](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [官方 Hiera Tiny 权重](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt)

源码及 149 MiB 权重位于深圳 1 机 `/data2/chenyiteng/models/size-sam/{upstream,sam2.1_hiera_tiny.pt}`。在视觉主线部署目录运行 `bash ops/start_size_sam.sh 6 18966`。每个环境以唯一回合 ID 调用 `reset → observe → reset`。深度单位为米，外参是世界到 OpenCV 相机。纠错时调用 `refine(rgb, box_xyxy, direct_uv)`，原点与细化结果一并记录。

[服务启动](../../../exports/visual-steering-1202/ops/start_size_sam.sh) · [客户端](../../../exports/visual-steering-1202/inference/size_sam_client.py) · [真实 RGB-D 回放](../../../exports/visual-steering-1202/ops/size_sam_replay.py) · [与仿真真值对照](../../../exports/visual-steering-1202/ops/score_size_sam.py)
