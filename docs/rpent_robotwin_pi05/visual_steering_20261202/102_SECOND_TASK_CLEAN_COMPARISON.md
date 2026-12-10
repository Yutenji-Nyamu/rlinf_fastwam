# RoboTwin 第二个任务选什么

优先考虑 **物品放入抽屉（put_object_cabinet）**。四模型 clean 均值 49.25%，官方 50 条轨迹长 260–284 帧，中位 269。上一个尺寸排序的对应值是 39.75% 和 464.5 帧。抽屉任务的操作臂随物体左右位置改变，另一只手要抓把手、把抽屉拉开，最后放置点跟随抽屉移动。三类提示的目标和启停时刻可以直接从任务动作区分。这次只做选题。

第一次选题时用过 π0.5、FastWAM、X-VLA 的榜单，也看过 π0 和更大数据配方。这里按新要求重新计算全部 50 题。每题取 π0.5、π0、FastWAM、OpenWAM 的 clean→clean 百分数做等权算术平均。π0 为榜单的单任务 SFT，π0.5 和 FastWAM 是多任务合训。OpenWAM 是作者公布的 clean-only Clean2Random 权重，每任务 100 局。各列反映对应发布配方，均值用于选题。示教长度来自本项目冻结的 2,500 条官方 clean 清单，每题 50 条。表格按均值由低到高排，先去掉单一抓放、按一下按钮等任务，再看动作阶段能否看清、长度是否适中。[第一次选题](44_SINGLE_TASK_PILOT.md) · [RoboTwin 榜单与协议](https://robotwin-platform.github.io/leaderboard.html) · [榜单原始 JSON](https://robotwin-platform.github.io/data/robotwin_leaderboard.json) · [OpenWAM 作者逐题回执](https://github.com/OpenWAM-Official/OpenWAM/issues/46#issuecomment-6118279946) · [官方轨迹长度清单所在版本](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1)

## 候选的取舍

| 建议 | 任务 | 均值 | 50 条示教帧数范围 | 哪一步值得研究 |
|---|---|---:|---|---|
| 首选 | 物品放入抽屉 | 49.25% | 260–284 | 一手抓物，另一手开抽屉，随后按抽屉当前位置放入。能检验左右手、移动目标，以及前一阶段标记的消退。 |
| 备选 | 双手交接积木 | 56.25% | 272–314 | 左手提起、右手接稳、左手松开、放到蓝色目标上。适合单独检验接收手抓点和放手时机。 |
| 困难备选 | 挂杯 | 22.75% | 325–373 | 左手暂放，右手重抓，再将杯柄对准挂钩。已有 3 条成功恢复可复看；即使点选正确，姿态误差也直接影响成败。 |
| 同类对照 | 叠三块 | 69.50% | 453–493 | 叠放可复用三块对象的监视和提示；长度与首题接近，FastWAM 和 OpenWAM 已达 89% 和 95%。 |

尺寸排序、挂杯、柜子、交接积木在去掉单任务 π0 后的三种合训/clean 模型均值，分别为 50.67%、26.67%、43.00%、60.00%。前三个候选的相对难度不变。真实恢复条数取 12 月 7 日归档，仅用于说明既有材料。[抽屉代码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/put_object_cabinet.py) · [交接积木代码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/handover_block.py) · [挂杯代码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/hanging_mug.py) · [既有采集盘点](../../../exports/visual-steering-1202/public/data-freeze-by-task-1207.json)

## 50 个任务的 clean 成功率

百分数单位为 %，末列是 50 条 clean 示教的中位帧数。[机器可读结果，含长度范围和历史恢复库存](../../../exports/visual-steering-1202/public/second-task-50-clean-comparison.json)

| 序号 | 任务 | π0.5 | π0 | FastWAM | OpenWAM | 四模型均值 | 中位帧数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `hanging_mug` | 17 | 11 | 14 | 49 | 22.75 | 335.5 |
| 2 | `move_stapler_pad` | 20 | 0 | 33 | 76 | 32.25 | 156 |
| 3 | `blocks_ranking_size` | 45 | 7 | 52 | 55 | 39.75 | 464.5 |
| 4 | `turn_switch` | 52 | 27 | 39 | 54 | 43.00 | 96 |
| 5 | `stamp_seal` | 53 | 3 | 30 | 89 | 43.75 | 144 |
| 6 | `place_mouse_pad` | 34 | 7 | 55 | 90 | 46.50 | 148.5 |
| 7 | `put_object_cabinet` | 39 | 68 | 42 | 48 | 49.25 | 269 |
| 8 | `handover_block` | 30 | 45 | 66 | 84 | 56.25 | 279 |
| 9 | `scan_object` | 49 | 18 | 68 | 93 | 57.00 | 168.5 |
| 10 | `place_fan` | 66 | 20 | 59 | 93 | 59.50 | 145 |
| 11 | `place_dual_shoes` | 70 | 15 | 67 | 89 | 60.25 | 223.5 |
| 12 | `pick_diverse_bottles` | 66 | 27 | 72 | 77 | 60.50 | 121 |
| 13 | `place_a2b_right` | 68 | 27 | 60 | 89 | 61.00 | 146.5 |
| 14 | `move_pillbottle_pad` | 46 | 21 | 92 | 96 | 63.75 | 143.5 |
| 15 | `place_a2b_left` | 71 | 31 | 69 | 87 | 64.50 | 149 |
| 16 | `place_bread_basket` | 63 | 17 | 87 | 92 | 64.75 | 229 |
| 17 | `place_can_basket` | 56 | 41 | 77 | 87 | 65.25 | 249.5 |
| 18 | `place_cans_plasticbox` | 31 | 34 | 98 | 98 | 65.25 | 287 |
| 19 | `place_object_basket` | 70 | 16 | 82 | 95 | 65.75 | 245 |
| 20 | `open_microwave` | 86 | 80 | 17 | 82 | 66.25 | 431 |
| 21 | `place_object_scale` | 78 | 10 | 83 | 94 | 66.25 | 144 |
| 22 | `blocks_ranking_rgb` | 72 | 19 | 81 | 96 | 67.00 | 462 |
| 23 | `click_bell` | 31 | 44 | 95 | 100 | 67.50 | 77 |
| 24 | `place_phone_stand` | 65 | 35 | 85 | 85 | 67.50 | 126 |
| 25 | `put_bottles_dustbin` | 78 | 54 | 55 | 83 | 67.50 | 655.5 |
| 26 | `place_bread_skillet` | 76 | 23 | 85 | 92 | 69.00 | 165 |
| 27 | `stack_blocks_three` | 77 | 17 | 89 | 95 | 69.50 | 472 |
| 28 | `place_shoe` | 82 | 28 | 87 | 98 | 73.75 | 179 |
| 29 | `pick_dual_bottles` | 72 | 57 | 87 | 85 | 75.25 | 123 |
| 30 | `stack_bowls_three` | 81 | 66 | 80 | 83 | 77.50 | 470.5 |
| 31 | `place_object_stand` | 85 | 36 | 94 | 96 | 77.75 | 139 |
| 32 | `move_can_pot` | 60 | 58 | 96 | 100 | 78.50 | 150.5 |
| 33 | `beat_block_hammer` | 93 | 43 | 82 | 99 | 79.25 | 113.5 |
| 34 | `press_stapler` | 79 | 62 | 90 | 90 | 80.25 | 117.5 |
| 35 | `place_empty_cup` | 96 | 37 | 90 | 100 | 80.75 | 172 |
| 36 | `click_alarmclock` | 65 | 63 | 99 | 99 | 81.50 | 83 |
| 37 | `move_playingcard_away` | 84 | 53 | 94 | 97 | 82.00 | 116 |
| 38 | `rotate_qrcode` | 90 | 68 | 81 | 90 | 82.25 | 154 |
| 39 | `stack_blocks_two` | 91 | 42 | 99 | 100 | 83.00 | 313 |
| 40 | `open_laptop` | 93 | 85 | 84 | 93 | 88.75 | 221.5 |
| 41 | `place_burger_fries` | 82 | 80 | 97 | 97 | 89.00 | 241 |
| 42 | `dump_bin_bigbin` | 92 | 83 | 94 | 99 | 92.00 | 175.5 |
| 43 | `lift_pot` | 98 | 84 | 91 | 100 | 93.25 | 111 |
| 44 | `stack_bowls_two` | 94 | 91 | 94 | 96 | 93.75 | 312 |
| 45 | `adjust_bottle` | 99 | 90 | 99 | 90 | 94.50 | 143 |
| 46 | `place_container_plate` | 92 | 88 | 100 | 98 | 94.50 | 157 |
| 47 | `handover_mic` | 98 | 98 | 98 | 90 | 96.00 | 222 |
| 48 | `grab_roller` | 99 | 96 | 100 | 100 | 98.75 | 93 |
| 49 | `shake_bottle` | 100 | 97 | 100 | 100 | 99.25 | 246.5 |
| 50 | `shake_bottle_horizontally` | 99 | 99 | 100 | 100 | 99.50 | 275.5 |
