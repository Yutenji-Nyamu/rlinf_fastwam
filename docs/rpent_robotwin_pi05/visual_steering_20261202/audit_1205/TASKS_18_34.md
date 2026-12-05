# 第18–34任务实图复核（v3旧快照）

日期：2026-12-05。输入：`E:/robotwin-review-20261204/site-v2/gallery.json`，`generated_at=1796447910.74802`；排序索引17..33，共17任务、51条轨迹，全部为`stage_source_target_v3`。本次先看overview-03..06，再逐条放大重要阶段图，补看再抓取、画外、提篮终点等8帧；同时逐条读segments、verified_events和guidance来源。未把这次旧图检查称为v4验收，也未声称看过2500条全量图像。

## 直接交给v4的共同修订

1. **消费源点**：完成抓取后，原抓取圆点应消失；纯搬运、持物、完成段不保留旧源点。微波炉ep34的第二次真实再抓取、面包篮ep28的第二个面包、提篮阶段的新把手抓取必须保留。
2. **目标指对象/作用区域**：垫中心、盘中心、锅内、篮内、秤盘这些十字大多已经正确；不要因先前TCP点的偏差而整体推翻。锅柄TCP、持物暂存TCP、夹爪最终位置不能默认当高层任务目标。真实空中目标可以保留，但说明和坐标应对应物体到达目标，不能只是“Left TCP”。
3. **可见物体却缺源点**：碗盘ep37、空杯ep32、双罐盒ep25均在f0仍可见右侧目标物体，但source消失。标签`source=true`且有真实grasp，渲染后无点；结合旧事件投影路径，优先排查TCP投影越界导致的丢点。应该给可见可操作部位，不能把“TCP在画外”当成“对象不可见”。
4. **两臂按真实执行角色**：锅任务ep33是左面包/右锅，ep0、30相反；罐篮ep18是右罐/左提篮，ep0、24相反。抽样旧图颜色与这些动作臂一致，问题主要是多余/残留点及目标语义，不是所有双臂都标反。

下列ep、f均为JSON里的**零基索引**。图片均在`E:/robotwin-review-20261204/site-v2/images/`，不复制大体积素材。

## 18. open_microwave

- 已看ep0/34/23 overview及f240/349/261；额外放大ep34 f687、778。三条第一抓取点落在未打开时门边位置，开门后仍残留：ep0在grasp55后f240/425，ep23在grasp56后f261/465都留旧点。
- ep34确有grasp54→release644→grasp729，f687应保留第二次待抓点，f778应消费该点；不能统一删除这个任务全部后半程圆点。
- 十字来自`reviewed_demonstrated_stage_goal`，描述直接写TCP/夹爪终点。改成门自由边/把手应到的打开位置，保留开门方向语言。实体铰链运动不应被当作松手放置。
- 证据：[第二次再抓取 f687](/E:/robotwin-review-20261204/site-v2/images/open_microwave-34-0687-marked.webp)、[已抓住后 f778](/E:/robotwin-review-20261204/site-v2/images/open_microwave-34-0778-marked.webp)。

## 19. pick_diverse_bottles

- 三条ep0/4/10已看f90/98/91，双臂源点均在抓取60/65/62后仍保留。目标十字成对存在，末帧也保留四个点。
- `reviewed_demonstrated_stage_goal`描述“left/right arm elevated endpoint”。应只保留两瓶各自的高层空中到达点；圆点在抓取后消费。目标点的参照物应写瓶身/瓶子目标位置，方向“保持直立、左/右瓶对应关系”留在语言中。
- ep4中段两瓶进入图像上缘，不能因对象部分画外而继续画原桌面抓点。证据：[ep4 f98](/E:/robotwin-review-20261204/site-v2/images/pick_diverse_bottles-04-0098-marked.webp)。

## 20. pick_dual_bottles

- 三条ep0/49/17已看f94/85/88：双臂角色与瓶子一致，搬运时仍留最初抓取圆点。左/右空中十字都有，但来源同样是最后TCP姿态。
- 修法与上一任务一致：抓取后两圆点消费；十字表示两瓶应到的空中位置，直立和不松手由语言表达。不要用更多沿途暂存点解释普通运输。
- 证据：[ep49 f85](/E:/robotwin-review-20261204/site-v2/images/pick_dual_bottles-49-0085-marked.webp)。

## 21. place_a2b_left

- ep0/39/34已看f99/91/100及overview终态：分别是右手粉车→手机左侧、左手青车→订书机左侧、右手红订书机→卡盒左侧。十字为`reviewed_destination_surface`，语义是相对B的桌面落点，当前位置合理。
- 三条搬运段都留旧`recorded_grasp_tcp`圆点；完成段无点，完成清理本身正确。仅消费搬运段圆点，保留明确相对落点和各自动作臂。
- 证据：[ep0 f99](/E:/robotwin-review-20261204/site-v2/images/place_a2b_left-00-0099-marked.webp)。

## 22. place_a2b_right

- ep0/1/31已看f98/92/99：目标分别是木块右侧、红订书机右侧、绿车右侧的桌面区域，surface十字与指令一致。完成段无点。
- 三条搬运段的旧抓取圆点需消费；不把相对目标改成B的中心，否则改变“放到右侧”的语义。
- 证据：[ep31 f99](/E:/robotwin-review-20261204/site-v2/images/place_a2b_right-31-0099-marked.webp)。

## 23. place_bread_basket

- ep0/40/28已看f91/90/92及全阶段overview。篮内surface十字正确，末段均无点。
- 保留执行差异：ep0双臂同时拿两面包后顺序放；ep40单左臂只放一块；ep28左臂先放一块，再到桌上抓第二块。ep28第二次grasp204属于新源点，不是残留。
- ep0两臂已抓住时仍留两源点，ep40/28搬运也留旧源点；均消费。篮内目标在各自放置段保留，另一臂仅持物时不补无意义暂存十字。
- 证据：[双臂 ep0 f91](/E:/robotwin-review-20261204/site-v2/images/place_bread_basket-00-0091-marked.webp)。

## 24. place_bread_skillet

- ep0/30/33已看f88/117/104，额外看ep0 f135。ep0 f88将左十字画在锅柄附近TCP、右十字画在面包抬高暂存位置；这正是多余低层目标。ep30 f117与ep33 f104虽已有正确锅内中心，仍多一个持锅臂TCP十字。
- 面包放入阶段，应由**持面包的臂**标锅内部中心：ep0/30右臂青色，ep33左臂洋红。ep0 f135的锅内十字已正确。持锅只保持稳定时不新增夹爪十字；需要调整锅位时，应标锅要到的高层目标，而不是锅柄TCP。
- 三条完成段还留持锅臂原抓点；两臂抓取后都应消费圆点，完成时不残留。锅在移动时，目标来源必须对应当前阶段锅的稳定位置，不能从开始帧照搬锅中心一直用。
- 证据：[错误低层目标 ep0 f88](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-00-0088-marked.webp)、[正确锅内目标但有残留 ep0 f135](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-00-0135-marked.webp)、[换臂 ep33 f104](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-33-0104-marked.webp)。

## 25. place_burger_fries

- ep0/26/42已看f93/92/93及后续overview。托盘左右surface目标合理；左先放汉堡、右后放薯条，后段只保留当前托盘区域，完成无点，这部分正确。
- 三条左手搬运均留旧source；ep0/42还留右手旧source。右侧薯条部分移出图像时，旧桌面source不应继续显示。清除已完成的抓取点即可，保持托盘左右目标顺序。
- 证据：[ep42 f93](/E:/robotwin-review-20261204/site-v2/images/place_burger_fries-42-0093-marked.webp)。

## 26. place_can_basket

- ep0/18/24已看放罐f94/104/96，额外看ep18提篮终态f268。三条篮内surface十字均在篮内部，先放罐的目标语义已正确。
- 提篮是第二个独立操作：ep0/24右臂抓把手，ep18左臂抓把手。应在这个接近段显示把手圆点；提起后消费。现在末帧仍有旧把手source，且十字直接写“gripper/TCP endpoint”。
- 将提篮目标定义为篮子应到的空中位置，语言写保持直立/物体留篮内。放罐点进入提篮阶段后应清空；不能用罐子的旧抓点或篮底放置目标代替新把手操作。
- 证据：[放罐 ep18 f104](/E:/robotwin-review-20261204/site-v2/images/place_can_basket-18-0104-marked.webp)、[提篮 ep18 f268](/E:/robotwin-review-20261204/site-v2/images/place_can_basket-18-0268-marked.webp)。

## 27. place_cans_plasticbox

- ep0/25/26已看第二罐搬运f177/176/179，额外看ep25 f0。前后两个箱内surface目标与放置顺序一致；末段无点。后方目标在图像中可能被已放罐遮挡，不能仅凭重叠就改成“罐顶”目标，应保持箱内后槽语义。
- ep0/26第二放置段仍留右罐旧source；消费。ep25 f0明明可见右侧白罐、`source=true`且有right grasp55，但guidance没有右source，需补可见可抓部分，检查TCP越界路径。
- 证据：[缺右源 ep25 f0](/E:/robotwin-review-20261204/site-v2/images/place_cans_plasticbox-25-0000-marked.webp)、[第二目标 ep25 f176](/E:/robotwin-review-20261204/site-v2/images/place_cans_plasticbox-25-0176-marked.webp)。

## 28. place_container_plate

- ep0/37/12已看f91/105/92：碗/杯放到盘中心，surface十字正确；完成无点。ep0/12搬运仍留源点需消费。
- ep37 f0可见右侧浅绿碗，但源点缺失；第一阶段`source=true`、有grasp66，输出却只有盘中心十字。补碗可见边缘的操作圆点，不能整个省略。
- 证据：[缺源 ep37 f0](/E:/robotwin-review-20261204/site-v2/images/place_container_plate-37-0000-marked.webp)、[搬运 ep37 f105](/E:/robotwin-review-20261204/site-v2/images/place_container_plate-37-0105-marked.webp)。

## 29. place_dual_shoes

- ep0/9/44已看第二鞋f176/234/179；额外看ep9第一放置f123。鞋盒前、后两个surface目标正确，鞋尖朝左由语言说明，完成无点。
- 三条第一放置段额外生成右手画外暂存TCP目标：原x分别675.6、765.5、782.9，映射到右边界613。这个是低层避让/暂存动作，不是任务要求把鞋放到画外；不应默认添十字。保持右鞋/让开用语言，下一阶段目标为鞋盒后槽。
- 旧源点在抓取后都应消费。真正的后槽目标不能被保留的旧源点或此前边缘暂存点替代。
- 证据：[多余画外目标 ep9 f123](/E:/robotwin-review-20261204/site-v2/images/place_dual_shoes-09-0123-marked.webp)、[后槽目标 ep9 f234](/E:/robotwin-review-20261204/site-v2/images/place_dual_shoes-09-0234-marked.webp)。

## 30. place_empty_cup

- ep0/16/32已看f114/106/112；三条杯垫中心surface目标正确，终段无点。ep0/16搬运圆点需消费。
- ep32 f0右边仍可见蓝杯的一部分，source=true且有grasp77，输出只有杯垫十字；补可见杯沿/杯身操作点。画外抓取TCP不等于整只杯子不可见。
- 证据：[缺源 ep32 f0](/E:/robotwin-review-20261204/site-v2/images/place_empty_cup-32-0000-marked.webp)。

## 31. place_fan

- ep0/44/49已看f98/86/98：银/蓝/绿垫中心十字均已补上，属于正确高层放置目标。左右臂随轨迹变，颜色在三条中与实际动作臂一致。
- 搬运段旧抓取圆点需消费；终段已无点。风扇朝向由“front grille toward robot”等语言表达，不额外画一个普通十字假装编码旋转。
- 证据：[ep49 f98](/E:/robotwin-review-20261204/site-v2/images/place_fan-49-0098-marked.webp)。

## 32. place_mouse_pad

- ep0/45/6已看f101/115/96：灰/绿/红垫中心目标正确，左/右臂不同，末段均无点。
- 三条搬运均残留旧source，消费即可。长轴与垫对齐由当前子指令表达；红垫被夹爪遮挡不是换目标的理由。
- 证据：[ep6 f96](/E:/robotwin-review-20261204/site-v2/images/place_mouse_pad-06-0096-marked.webp)。

## 33. place_object_basket

- ep0/28/41已看各阶段overview和提篮末帧f253/291/246。投放阶段篮内surface目标正确；之后实际抓篮把手并提起，不能当成普通一次抓放而漏第二操作。
- ep0左手放物/右手提篮，ep28/41右手放物/左手提篮。新把手源点在接近段保留，提起段消费。目前三条提起末帧都留旧把手圆点，目标描述又是末端/夹爪位置。
- 提篮十字改成篮子要到的高层空中目标；先前投放目标在切换阶段时清除。不要把“当前篮把手位置”同时作为已完成source和新目标两点持续画着。
- 证据：[ep0 f253](/E:/robotwin-review-20261204/site-v2/images/place_object_basket-00-0253-marked.webp)、[换臂 ep28 f291](/E:/robotwin-review-20261204/site-v2/images/place_object_basket-28-0291-marked.webp)。

## 34. place_object_scale

- ep0/3/15已看f93/101/92：目标为秤的称重平台中心，非显示屏，位置与surface语义正确；鼠标/铃铛物体差异及动作臂均保留，末段无点。
- 搬运段仍留原桌面抓点，需消费。ep0秤盘被手臂遮挡时保留已确认平台目标，不能挪到显示区或夹爪上。
- 证据：[ep3 f101](/E:/robotwin-review-20261204/site-v2/images/place_object_scale-03-0101-marked.webp)。

## v4第二轮按什么看

- 逐任务同一组三条重看，优先确认：18再抓取、24锅中心与持锅冗余、26/33第二提篮、27/28/30可见对象缺source、29无意义画外暂存点。
- 通用检查只保留必要几项：抓取前有正确source；抓取后无旧source；当前高层目标持续到阶段完成；切阶段后旧目标消失；新再抓取和新对象操作不误删。
- 当前文件是人工视觉检查记录，不替代几何投影证据。新版页面必须明确v4版本；旧图修订清单不能计为新版已通过。

## v4增量复核：面包锅ep0，15:26快照

新`generated_at=1796455586.8826125`，该条`task_goal_v4`。已实际查看f0/28/88/135/151/153/158/164全部8张标记图和对应segments/guidance。

- 已修好：抓取后两源点消失；持锅臂/面包暂存TCP冗余十字移除；放面包段f135/151只剩右臂青色锅内中心目标；f153起完成段无点，持续到f164。
- 仍需修：抬锅段58–118仍复用`reference_frame=0, uv=[.314,.361]`，描述却写“Center of the skillet interior at the start of this stage”。f88十字已落在锅柄/夹爪附近，不是该帧锅内中心。这个段右臂只是持面包等待，最简修法是该段`right.target=false`，到119开始实际向锅放面包时再显示当前锅内中心；无需跟踪锅或新增低层目标。
- [待修 f88](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-00-0088-marked.webp)、[已正确 f135](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-00-0135-marked.webp)、[完成清理 f153](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-00-0153-marked.webp)。
- 展示文字小项：此边界是普通放面包释放，`boundary_note=换手／释放清理`中的“换手”不精确；这不影响标签输入。

## v4第二轮：15:57安装版，逐任务三变体

实际读取当前 `gallery.json`，`generated_at=1796457457.4856327`。本组17任务共51条，其中50条已标 `task_goal_v4`；面包锅ep0的版本已撤销、继续等待修订。已查看overview03–06中的三变体首帧／中间／末帧，并放大下列22张原尺寸关键图、对照其真实segments与guidance。这里的“未见新问题”只指本次展示帧，不代表全轨迹逐帧视觉验收。

**本次明确未修好的主要问题是移动锅的目标参考帧，而不是源点生命周期。** 面包锅ep30/33把“先移动锅、再向锅内放面包”合成一个阶段，目标仍固定在移动前的锅中心。ep30 f171十字在左下空桌，ep33 f151在右手旁；两条虽带v4版本，仍不能通过。

| 任务 | 三条episode | 新版实际观察与结论 |
|---|---|---|
| 18 open_microwave | 0 / 34 / 23 | 首次抓取后旧源消失，保留开门端点。额外放大ep34 f687：真实再抓取保留新源与下一开门目标；f778只剩目标，未误删再抓。 |
| 19 pick_diverse_bottles | 0 / 4 / 10 | 双臂源在抓前显示、抓后清除；抬升目标保留。overview未见旧桌面源残留。 |
| 20 pick_dual_bottles | 0 / 49 / 17 | 同上；两瓶变体的动作臂与颜色对应，未见新生命周期问题。 |
| 21 place_a2b_left | 0 / 39 / 34 | 抓后仅当前放置十字，完成后无点；不同物体与目标侧保留。 |
| 22 place_a2b_right | 0 / 1 / 31 | 同上，源点消费与终段清理正确。 |
| 23 place_bread_basket | 0 / 40 / 28 | 三变体保持实际单／双臂与两块面包顺序。额外ep28 f242只剩篮内目标，f313无点；第二次抓取未被整体删掉。 |
| 24 place_bread_skillet | 0 / 30 / 33 | **待修：三条不能整体算通过。** ep0撤销v4等待修；ep30 f171、ep33 f151仍固定旧锅位，详见下段。抓后源消失与释放后目标清除已经正确。 |
| 25 place_burger_fries | 0 / 26 / 42 | 双目标对应托盘两位置，先完成的一侧清除，末帧无点。overview未见新残留。 |
| 26 place_can_basket | 0 / 18 / 24 | 投罐结束清掉篮内目标；下一阶段改把手源与提篮目标。额外ep0 f163源在实际黑把手上，f245仅提篮十字，无旧投罐点。 |
| 27 place_cans_plasticbox | 0 / 25 / 26 | 缺右源已不再发生：ep25 f0用画外TCP边缘圆。ep25 f176只剩后槽目标，前槽／旧源已清。 |
| 28 place_container_plate | 0 / 37 / 12 | ep37 f0缺源已补成边缘圆；f105只剩盘中心，末帧无点。 |
| 29 place_dual_shoes | 0 / 9 / 44 | 原右侧画外避让十字已移除，改成鞋盒前／后槽目标。ep9 f123只有两槽目标；完成无点。 |
| 30 place_empty_cup | 0 / 16 / 32 | ep32 f0缺源已补成边缘圆；f112只剩杯垫中心，末帧无点。 |
| 31 place_fan | 0 / 44 / 49 | 三条首帧均原尺寸查看：TCP源在上部抓持结构附近，当前图片不足以判明显悬空；垫中心正确。ep49 f98只剩垫目标，末帧无点。 |
| 32 place_mouse_pad | 0 / 45 / 6 | 源消费、垫中心目标及完成清理正确，overview未见新问题。 |
| 33 place_object_basket | 0 / 28 / 41 | 原投放目标在提篮前消失。ep28 f209左源在篮把手，f291只有高层提篮终点，无旧物品源／投放十字。 |
| 34 place_object_scale | 0 / 3 / 15 | 当前目标仍是称重平台，源消费与完成清理正确，overview未见新问题。 |

### 必须回炉的两条已标v4面包锅

- **ep30 f171**：stage62–172同时包含移动锅与放面包；目标 `reference_frame=0, uv=[.2,.679]`，渲染 `(127.8,325.2)`，实际锅中心约 `(389,244)`。十字落空桌。这不是正确的任务目标移动，也不是简单颜色／粗细问题。
- **ep33 f151**：stage57–152同样把两个动作阶段合并；目标 `reference_frame=57, uv=[.794,.583]`，渲染 `(507.4,279.3)`，实际锅中心约 `(335,268)`。十字落右手旁。
- 修法：按真实动作拆成“定位锅”和“向定位后的锅投放”；前段持面包等待不画面包放置十字，后段从当前已定位锅内中心给目标。不要逐帧跟踪TCP，也不要把旧锅坐标一直当目标。拆分边界由实际帧／专家执行顺序确定。
- [ep30 f171](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-30-0171-marked.webp) · [ep33 f151](/E:/robotwin-review-20261204/site-v2/images/place_bread_skillet-33-0151-marked.webp)。

### 先前“可见对象缺源”的当前状态

当前三条都使用 `recorded_grasp_tcp` 的画外方向回退，**不再缺点**：cans25的原x644.1、container37的原x654.1、cup32的原x692.3均渲染到x613，方向文字明确是边缘提示。原尺寸图中的圆覆盖可见罐／碗／杯的边部。

这解决了“完全省略源点”，但不是模型确认了可见部位坐标。若要更贴合agent直接选可见操作部位的高层接口，后续应选图中可见部位的明确点；不能把边界clamp偶然与物体重叠当成新的几何证据。此项与面包锅的大幅错位分开记录，不混作同一错误。

本组所有已显示源点的来源都是 `recorded_grasp_tcp`；已实际放大的风扇、把手等尚未发现像恢复滚筒那样明确高出表面的15–25像素偏差，因此不把“使用TCP”本身判为错标。恢复滚筒的真实投影偏差另见恢复复核记录／上报。

### 面包锅分段根因修复与全50条CPU回执

`refine_receiver_stage.py` 从归档 `scene_info.info['{a}']` 获取锅臂，再按原canonical动作中的六关节命令识别“锅臂单独定位结束→面包臂开始放入”。不从TCP轨迹生成目标，不改变state/actions。只拆同时包含锅定位和面包释放的混合段，原本独立的放置段保持。

- 全50条dry-run：**29条拆段、21条已独立，无needs_review**。50条在面包放入期间，锅臂命令变化均为0；首个面包动作变化为0.00156–0.00312，明显高于1e-6数值容差。
- ep30拆为62–124定位锅、125–172放面包；ep33拆为57–115定位锅、116–152放面包。ep0保留原119–152放面包段。
- `review_destination_points.py` 已核到真实接入顺序：旧缓存通过`_receiver_v2`失效；先拆段，再取新段首／中／末原图和新段首overlay；旧段号不再套到新分段；模型收到动作依据与新阶段文本，重新选择当前锅中心。
- 回执：`exports/visual-steering-1202/private/receiver-refinement-all50.out`。此处是代码接入与动作证据验收；新渲染图的视觉验收在下一条记录。

## 16:15新版修订图验收

当前 `gallery.generated_at=1796458556.7679138`。本轮实际放大29张现用图，核对对应segments、reference_frame、原始uv与标记生命周期；没有引用目录中未被当前JSON选中的旧图。

### 面包锅三条：旧空桌目标已修正

| 轨迹 | 定位锅阶段实看 | 放入阶段实看、当前目标 | 释放后实看 | 结论 |
|---|---|---|---|---|
| ep0 | f88无点 | f135/f151，ref119，uv `[.590,.521]` → `(377,250)`，落定位后锅内中心 | f153无点 | 通过本次展示帧复核 |
| ep30 | f93无点 | f148/f171，ref125，uv `[.605,.517]` → `(387,248)`，不再落左下空桌 | f173无点 | 通过本次展示帧复核 |
| ep33 | f86无点 | f134/f151，ref116，uv `[.522,.544]` → `(334,261)`，不再落右手旁空桌 | f153无点 | 通过本次展示帧复核 |

三条f0也均实际查看：只有面包与锅柄两个源圆，没有尚未定位锅的提前十字。锅臂与面包臂左右互换的ep33保持正确颜色。定位后各放入阶段锅臂命令不再改变，目标在所看的中／末帧均落同一锅内位置。

此次本地导出不含目标参考帧119/125/116的独立raw文件，未声称看过这些文件；已看的实际图是上表中／末帧，参考帧取值来自真实标签，接收体稳定来自前述动作回执。源点的初帧与显示图直接对应。

### 同轮其它修订交叉核验

| 任务/轨迹 | 实看关键帧 | 当前坐标与结果 |
|---|---|---|
| click_alarmclock ep16 | f0/69/95 | `ref0, uv [.188,.321]` → `(120,154)`，十字落闹钟上部绿色按钮；无虚构抓物源，按压后f95清除。 |
| move_stapler_pad ep23 | f0/36/73/119/172 | 源由TCP代理改为可见订书机体：`ref0, uv [.672,.529]` → `(429,253)`，实际图上落物体；垫目标`(.664,.800)` → `(424,383)`。f73抓后无源，f172完成无点。这里是“移动订书机”，不是press_stapler。 |
| put_object_cabinet ep32 | f91/156/195/226/248 | 把手源`ref91, uv [.469,.285]` → `(300,137)`，对应当前银条中心；f156只剩开抽屉终点。f195/f226的左臂目标`uv [.500,.425]` → `(320,204)`在已打开抽屉内部，分别ref186/205；f248清掉全部标记。 |
| turn_switch ep24 | f65 | `ref9, uv [.913,.308]` → `(583,148)`，十字落白色开关面板上的操作部位；不附一个错误的被持物源。此行仅本帧视觉核验。 |

本轮上述修订没有发现需要再次退回的具体像素问题。记录只说明所列真实样例的改动已对齐，不把这次图例验收替代全2500条或训练效果。
