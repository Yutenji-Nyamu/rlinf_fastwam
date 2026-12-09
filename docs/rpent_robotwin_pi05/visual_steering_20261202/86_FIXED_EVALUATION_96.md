# 尺寸排序正式评测的 96 个场景与指令

2026-12-09，正式评测采用 `official96-training-seen-v2`。每一行是一道固定的评测题。当前排期是原基座和七个训练版本各裸跑 96 局，每个模型在同一场景收到同一句整任务指令。固定表亦可供以后单独安排的对照使用。[当前队列与记录方式](91_SORTING_QUEUE_FORECAST.md)

## 选场景和定指令

1. 官方 clean 专家从候选种子 100000 开始实际执行。候选到 100104 时，累计 96 个通过规划且达到官方成功条件。跳过的 9 个候选见清单。每个通过场景都有三块初始位姿、实际左右臂绑定和专家结果。
2. 逐局核对专家执行回执、官方场景模板、原训练文件和示教编号。50 条训练轨迹共有 33 种原句，这张表使用其中 25 种。八种模型共享 96 对。正式队列直接加载 Git 所存的清单，入口校验包括句子、顺序和场景元数据的完整签名。
3. 96 个场景和其中 89 句沿用首版。4 句明确要求先抓大块，3 句对抓取顺序有歧义。官方示教的动作依次处理小、中、大块，原生成功条件看最终排列、位置和开爪。本版给上述 7 局选了原训练中描述终局的合法句子。官方 50 条原始训练数据继续原样使用。八组裸跑全程使用表中对应的整任务指令。

[正式清单](../../../exports/visual-steering-1202/public/size-official96-training-seen-v2.json) · [首版存档](../../../exports/visual-steering-1202/public/size-official96-training-seen-v1.json) · [逐条核验程序](../../../exports/visual-steering-1202/ops/size_review_official96.py) · [固定表校验](../../../exports/visual-steering-1202/inference/size_fixed_official96.py) · [官方评测入口](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/script/eval_policy.py#L144-L239) · [任务执行与成功判定](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/blocks_ranking_size.py)


场景分配 SHA-256 为 `0b50922eb23e5796ecd441c807de6a273efd65545995cf1b1d72cfee851d4d27`。17 局的句子明确提到手臂，其余使用相应场景有效的排序指令。

## 七句调整

| 种子 | 首版原句 | 本次固定句 |
|---|---|---|
| 100016, 100051, 100075 | Set large block first, medium block second, and small block third, ordered at the center. | Set large block, medium block, and small block in the center area, arranging from largest to smallest. |
| 100021, 100043 | Pick large block, medium block, and small block sequentially and move them to the center. | Bring large block, medium block, and small block to the center, sorting largest to smallest. |
| 100093, 100103 | Grab large block, place it, then medium block and small block, arranging by size centrally. | Grab large block, medium block, and small block, set them centrally, ordered by size. |

## 逐局清单

手臂列按大／中／小块排列。示教编号来自官方 clean 数据，按文件内从 0 起的编号登记。

| 种子 | 手臂 | 固定整任务原句 | 来源示教 |
|---:|---|---|---|
| 100000 | 左／右／左 | Organize large block, medium block, and small block in the center of the table by size, largest first. | 6, 8, 41 |
| 100001 | 左／右／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100002 | 左／右／左 | Organize large block, medium block, and small block in the center of the table by size, largest first. | 6, 8, 41 |
| 100003 | 左／右／左 | Organize large block, medium block, and small block in the center of the table by size, largest first. | 6, 8, 41 |
| 100004 | 右／左／右 | Align large block, medium block, and small block by size from left to right at the center. | 31 |
| 100005 | 左／右／左 | Place large block, medium block, small block centrally and arrange largest to smallest. | 46 |
| 100006 | 右／右／左 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100007 | 左／右／左 | Organize large block, medium block, and small block in the center of the table by size, largest first. | 6, 8, 41 |
| 100008 | 左／右／左 | Bring large block, medium block, and small block to the center using the left arm, the right arm, and the left arm. | 37 |
| 100009 | 右／左／左 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100010 | 右／左／右 | Shift large block, medium block, and small block to the center and align by size. | 11, 43 |
| 100011 | 右／左／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100012 | 右／右／右 | Align large block, medium block, and small block by size from left to right at the center. | 31 |
| 100013 | 右／左／左 | Move large block with the right arm, medium block with the left arm, and small block with the left arm to arrange them. | 16 |
| 100014 | 右／左／右 | Position large block, medium block, and small block centrally, ordered from largest to smallest. | 29 |
| 100015 | 右／左／右 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100016 | 右／左／左 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100018 | 左／右／右 | Bring large block, medium block, small block to the table's center and position them left to right. | 10, 15 |
| 100019 | 右／左／左 | Put large block, medium block, and small block in the center by size. | 17 |
| 100020 | 右／右／左 | Move large block, medium block, and small block to the center and align. | 13 |
| 100021 | 左／右／左 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100022 | 右／右／左 | Put large block, medium block, and small block in the center by size. | 17 |
| 100023 | 右／左／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100024 | 左／左／右 | Put large block, medium block, and small block in the center by size. | 17 |
| 100025 | 左／右／左 | Arrange blocks large block, medium block, and small block in decreasing size order. | 12, 24 |
| 100026 | 左／左／右 | Position large block, medium block, and small block centrally, ordered from largest to smallest. | 29 |
| 100027 | 右／左／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100028 | 左／右／右 | Bring large block, medium block, small block to the table's center and position them left to right. | 10, 15 |
| 100029 | 右／左／左 | Take large block with the right arm, medium block with the left arm, and small block with the left arm to the middle. | 3 |
| 100031 | 左／左／左 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100032 | 左／右／右 | Move large block, medium block, and small block to the center and align. | 13 |
| 100033 | 右／右／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100036 | 右／左／左 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100037 | 右／右／左 | Using your tools, align large block, medium block, small block by size in the center. | 7 |
| 100038 | 左／右／右 | Use the left arm, the right arm, and the right arm to bring large block, medium block, small block to the center. | 32 |
| 100039 | 右／左／右 | Move large block, medium block, and small block to the table center in size order. | 20 |
| 100040 | 右／左／左 | Take large block with the right arm, medium block with the left arm, and small block with the left arm to the middle. | 3 |
| 100041 | 左／左／右 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100042 | 左／右／右 | Use the left arm, the right arm, the right arm to place large block, medium block, and small block by size at the center. | 26 |
| 100043 | 右／右／左 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100044 | 左／右／左 | Use the left arm, the right arm, and the left arm to arrange large block, medium block, small block in order here. | 19 |
| 100045 | 左／右／右 | Grab large block, medium block, and small block, set them centrally, ordered by size. | 5, 21, 30, 35, 44 |
| 100046 | 右／右／左 | Use the right arm, the right arm, the left arm to place large block, medium block, and small block by size at the center. | 23 |
| 100047 | 左／右／右 | Use the left arm, the right arm, and the right arm to bring large block, medium block, small block to the center. | 32 |
| 100048 | 左／左／右 | Put large block, medium block, and small block in the center by size. | 17 |
| 100049 | 左／右／右 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100050 | 左／左／右 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100051 | 右／左／右 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100053 | 右／左／右 | Arrange blocks large block, medium block, and small block in decreasing size order. | 12, 24 |
| 100054 | 右／右／左 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100055 | 右／左／右 | Using your tools, align large block, medium block, small block by size in the center. | 7 |
| 100056 | 左／右／右 | Using your tools, align large block, medium block, small block by size in the center. | 7 |
| 100057 | 右／左／左 | Move large block, medium block, and small block to the table center in size order. | 20 |
| 100059 | 右／左／左 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100060 | 左／右／左 | Place large block, medium block, small block centrally and arrange largest to smallest. | 46 |
| 100061 | 右／左／左 | Grab large block, medium block, and small block, set them centrally, ordered by size. | 5, 21, 30, 35, 44 |
| 100062 | 左／左／右 | Bring large block, medium block, small block to the table's center and position them left to right. | 10, 15 |
| 100063 | 左／右／右 | Place large block, medium block, small block centrally and arrange largest to smallest. | 46 |
| 100064 | 左／左／右 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100065 | 左／右／右 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100066 | 左／右／左 | Use the left arm, the right arm, and the left arm to arrange large block, medium block, small block in order here. | 19 |
| 100067 | 左／右／左 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100068 | 右／左／左 | Shift large block, medium block, and small block to the center and align by size. | 11, 43 |
| 100069 | 右／左／左 | Move large block, medium block, and small block to the table center in size order. | 20 |
| 100070 | 右／左／右 | Align large block, medium block, and small block by size from left to right at the center. | 31 |
| 100071 | 右／左／右 | Move large block, medium block, and small block to the center and align. | 13 |
| 100072 | 左／左／右 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100073 | 右／左／右 | Take large block with the right arm, medium block with the left arm, and small block with the right arm to the middle. | 14 |
| 100074 | 左／右／右 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100075 | 右／左／右 | Set large block, medium block, and small block in the center area, arranging from largest to smallest. | 48 |
| 100076 | 左／右／左 | Move large block, medium block, and small block to the center and align. | 13 |
| 100077 | 左／右／右 | Use the left arm, the right arm, and the right arm to bring large block, medium block, small block to the center. | 32 |
| 100079 | 右／左／左 | Position large block, medium block, and small block centrally, ordered from largest to smallest. | 29 |
| 100080 | 右／左／右 | Take large block with the right arm, medium block with the left arm, and small block with the right arm to the middle. | 14 |
| 100081 | 左／右／右 | Align large block, medium block, and small block by size from left to right at the center. | 31 |
| 100082 | 左／右／右 | Organize large block, medium block, and small block in the center of the table by size, largest first. | 6, 8, 41 |
| 100083 | 左／右／左 | Bring large block, medium block, and small block to the center using the left arm, the right arm, and the left arm. | 37 |
| 100084 | 右／左／左 | Arrange large block, medium block, and small block by size at the center. | 33, 34 |
| 100085 | 右／左／右 | Transfer large block, medium block, small block to the center, aligning from largest to smallest. | 22, 27 |
| 100086 | 右／右／左 | Arrange blocks large block, medium block, and small block in decreasing size order. | 12, 24 |
| 100088 | 右／右／左 | Transfer large block, medium block, small block to the center, aligning from largest to smallest. | 22, 27 |
| 100089 | 右／右／左 | Using your tools, align large block, medium block, small block by size in the center. | 7 |
| 100090 | 右／左／右 | Take large block with the right arm, medium block with the left arm, and small block with the right arm to the middle. | 14 |
| 100091 | 左／右／左 | Use the left arm, the right arm, and the left arm to arrange large block, medium block, small block in order here. | 19 |
| 100092 | 右／右／左 | Align large block, medium block, and small block by size from left to right at the center. | 31 |
| 100093 | 左／右／左 | Grab large block, medium block, and small block, set them centrally, ordered by size. | 5, 21, 30, 35, 44 |
| 100094 | 左／右／左 | Shift large block, medium block, and small block to the center and align by size. | 11, 43 |
| 100095 | 左／右／右 | Bring large block, medium block, small block to the table's center and position them left to right. | 10, 15 |
| 100096 | 左／右／左 | Move large block, medium block, and small block to the table center in size order. | 20 |
| 100097 | 左／右／右 | Position large block, medium block, and small block centrally, ordered from largest to smallest. | 29 |
| 100098 | 左／右／左 | Bring large block, medium block, and small block to the center using the left arm, the right arm, and the left arm. | 37 |
| 100099 | 左／右／右 | Move large block, medium block, and small block to the center and align. | 13 |
| 100100 | 左／左／右 | Shift large block, medium block, and small block to the table's center and sort by size. | 36 |
| 100101 | 左／左／右 | Bring large block, medium block, and small block to the center, sorting largest to smallest. | 18 |
| 100103 | 左／右／右 | Grab large block, medium block, and small block, set them centrally, ordered by size. | 5, 21, 30, 35, 44 |
| 100104 | 左／左／左 | Move large block, medium block, and small block to the center and align. | 13 |
