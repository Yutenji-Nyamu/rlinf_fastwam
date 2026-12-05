# 50任务的点语义表

这是逐任务复核的目标含义，不是“2500条均已验收”的声明。每条仍核实际对象、左右手、执行分支和时间顺序；实时复核数量见21。圆／十字是外观，源／目标是语义，抓／放是物理事件，三者分开保存。

| 任务 | 圆点代表 | 十字代表／需保留的阶段 |
|---|---|---|
| adjust_bottle | 瓶子实际抓持部位 | 抬起并扶正的空中目标，保持持握；越界显示方向 |
| beat_block_hammer | 锤柄抓点 | 方块受击区域；朝向文字说明锤头接触 |
| blocks_ranking_rgb | 当前颜色方块抓点 | 本次排序位置，逐块切换 |
| blocks_ranking_size | 当前大小方块抓点 | 本次排序位置，逐块切换 |
| click_alarmclock | 实际操作接触部位按阶段需要 | 闹钟按钮／按压区 |
| click_bell | 实际操作接触部位按阶段需要 | 铃的按压区 |
| dump_bin_bigbin | 小桶抓持部位，换手后按实际手 | 中间暂放、重新抓取、接收大桶上方倾倒位置；画外方向 |
| grab_roller | 左右把手 | 两手协调举起的空中目标 |
| handover_block | 交出手和接收手分别抓点 | 空中交接位置，然后接收手的垫面目标 |
| handover_mic | 两手实际麦克风抓持部位 | 空中呈现／接收，交接后持物终点 |
| hanging_mug | 首次抓杯、重抓杯分别标 | 中间暂放位置，然后杯把套入的挂钩接触点 |
| lift_pot | 两侧把手接触点 | 两手共同抬锅终点 |
| move_can_pot | 被移动罐体抓点 | 锅旁同侧桌面位置；源码按动作臂取锅中心左右0.18米，不放锅内 |
| move_pillbottle_pad | 药瓶抓持部位 | 蓝垫接收中心 |
| move_playingcard_away | 牌盒抓点 | 向外移的实际放置位置；画外保留原投影和边缘方向 |
| move_stapler_pad | 订书机抓点 | 垫面接收中心，朝向单独说明 |
| open_laptop | 盖沿接触点 | 该开盖阶段的空中终点 |
| open_microwave | 当前门沿／把手接触点 | 本段开门终点；有换抓则保留前后两段 |
| pick_diverse_bottles | 对应瓶子抓点 | 对应空中持物目标；不伪造释放 |
| pick_dual_bottles | 两手各自瓶子抓点 | 两个持物目标，分别用动作臂颜色 |
| place_a2b_left | A抓点 | B左侧的实际空位 |
| place_a2b_right | A抓点 | B右侧的实际空位 |
| place_bread_basket | 面包抓点 | 篮子接收开口／内部 |
| place_bread_skillet | 锅柄和面包各自抓点 | 锅的空中呈现位置，再给面包落入的锅内目标 |
| place_burger_fries | 左手汉堡、右手薯条的抓点 | 托盘两个指定接收区；先放汉堡，再放薯条 |
| place_can_basket | 罐子抓点，之后篮把手 | 篮内投放目标，随后篮子举起目标 |
| place_cans_plasticbox | 当前罐体抓点 | 塑料箱内部，逐个更新 |
| place_container_plate | 容器实际抓持部位 | 盘内接收中心 |
| place_dual_shoes | 两只鞋各自抓点 | 各自摆放位置，朝向由指令说明 |
| place_empty_cup | 杯子抓点 | 杯垫中心 |
| place_fan | 风扇实际抓持部位 | 银垫接收位置，面向机器人写入文字 |
| place_mouse_pad | 鼠标抓点 | 鼠标垫目标位置 |
| place_object_basket | 物体抓点，之后篮把手 | 篮内接收目标，再给提篮目标 |
| place_object_scale | 物体抓点 | 秤承载平台 |
| place_object_stand | 物体抓点 | 架的实际支撑／接收部位 |
| place_phone_stand | 手机抓点 | 支架承托／插入位置，屏幕朝向写入文字 |
| place_shoe | 鞋抓点 | 实际摆放位置及朝向要求 |
| press_stapler | 操作接触部位按阶段需要 | 订书机按压部位 |
| put_bottles_dustbin | 每瓶当前持物手与接收手 | 各次空中交接目标，然后垃圾桶目标；画外显示方向 |
| put_object_cabinet | 物体手抓点、另一手把手点 | 把手拉开终点，再标打开的抽屉内部 |
| rotate_qrcode | 码牌抓持／操作部位 | 实际放回位置；旋转朝向由细语言表达 |
| scan_object | 被扫物和扫码枪两个抓点 | 被扫物呈现目标，扫码枪对准的条码／功能面 |
| shake_bottle | 瓶子抓点 | 举起目标、实际三周期六端点依次切换、恢复持姿目标 |
| shake_bottle_horizontally | 瓶子抓点 | 水平姿态目标、实际交替端点、恢复持姿；朝向写入文字 |
| stack_blocks_three | 当前方块抓点 | 当前堆叠支撑面，三次更新 |
| stack_blocks_two | 当前方块抓点 | 当前堆叠支撑面，两次更新 |
| stack_bowls_three | 当前碗抓持部位 | 当前底碗内的承接中心，随堆叠更新 |
| stack_bowls_two | 当前碗抓持部位 | 目标碗内承接中心，区分底碗暂放 |
| stamp_seal | 印章抓持部位 | 真实盖章接触区域，不是悬空TCP |
| turn_switch | 实际接触部位按阶段需要 | 开关操作区，拨动／按压方向写入文字 |

几何特殊处理有明确来源：本机固定版本RoboTwin专家脚本与实录姿态；视觉接口取GR00T2 G.2；功能目标与姿态分工取MOKA；多点旋转约束的后续备选取ReKep。不要只由任务名猜“正确坐标”；最终坐标来自每条轨迹的实际帧。
