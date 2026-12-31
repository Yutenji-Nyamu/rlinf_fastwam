"""Regenerate the small review index from private per-episode logs, from repository root."""
from pathlib import Path
import sys,os,json,hashlib
g=Path('docs/rpent_robotwin_pi05/visual_steering_20261202/gar')
p=Path(sys.argv[1])
q=g/'pi187'
import gzip,collections,math,statistics
from collections import Counter
rows=json.loads(gzip.decompress((p/'audit188-cases50.json.gz').read_bytes()))
hs=[h for r in rows for h in r['hist']]
failed=[r for r in rows if not r['a']]
edit=[h for h in hs if h['decision']=='edit']
def blocks(r):
 b={}
 for h in r['hist']:b.setdefault(h['start'],[]).append(h)
 return list(b.values())
bs=[(r,b) for r in rows for b in blocks(r)]
def timing(r):
 return next((h['start']for h in r['hist']if h['status']in('edited','partial')),10000)
def group(r):
 return '救回' if r['a'] and not r['p'] else '保住' if r['a'] else '误改' if r['p']else '函数救回' if r['f']else '三方失败'
labels='抽屉 交接 提篮 双罐 扫码'.split()
stage={'carry_or_release':'搬运或松手','below_table':'末态低于桌面','handover_or_place':'交接或放置','before_center':'未到交接区','no_lift':'首抓未提起','low_can':'罐抬升不足10cm','not_near_basket':'罐未进篮口附近','basket_low':'提篮不足','lift_or_hold':'提篮或保持','first_low':'第一罐低','second_low':'第二罐低','box_up':'带起盒子','transport_or_release':'搬运或释放','scanner_low':'扫码器未提起','object_low':'物品未提起','lost_object':'有一件末态过低','alignment_or_hold':'对准或保持'}

tracked={(r['t'],r['s']):r['points']for r in json.loads((p/'audit188-tracking188.json').read_bytes())}
recover={(r['t'],r['seed']):r for r in json.loads((q/'recovery188.json').read_bytes())['items']}
pilot=json.loads((p/'contacts188/reviewed.json').read_bytes())
first={(t,s):v for v in pilot for t,s,j in [v['case']] if j==0}
# Manual adjudication keyed by task and scene. Never supplied to the policy.
A={
(0,1842):'发现肥皂夹轴偏向长边，改抓姿。三次重画到上限，需拆出必要目标。',
(0,954):'把手闭合点偏高，单点修正后接受。目标残差增大，需排查重画本身的收益。',
(1,29):'拦下夹前横推，先对准再闭合。连续三改，最后没有余量审稿。',
(1,74):'纯 GAR 仅抬起 4.3 mm。修正闭爪前接近和夹持时序，两改后确认。保留。',
(2,41):'保留抓取，提前调整放罐位置，第二稿后确认。再测能否只给落点。',
(2,12):'在抓取阶段注意到低位横移。与 52 号判断相似，单独靠这条规则会误伤。',
(2,102):'看出松手偏篮后沿。只改落点有价值，需量化对准误差。',
(2,242):'察觉异常高抬和翻腕，并用风格或位置重画。需分清两者贡献。',
(4,97):'先核双手握持，改物品端，第一段结束前成功。仍应检查目标命中。',
(1,158):'纯稿 388 步可完成。320 步才改，试图避让目标垫，先保留末段。',
(2,52):'担心横拖，目标差 113→121 mm。首抓变坏，先核实物体随动，容许回退。',
(2,160):'因低位横移改高，数个要求未落实。对准时避免重写夹持段。',
(2,55):'因中段翻腕改了接近，先隔离高位异常，再看实际夹持。',
(2,182):'改了已对准的抓取后罐未入篮。只调整放罐，保留原抓点。',
(4,490):'把扫码器边缘当作抓偏。小幅纠正后反而更远，保持可靠一侧。',
(4,431):'物品端微调后丢失。纯稿 173 步完成，先检两物是否随手。',
(0,53):'原稿放行至 320。函数 198 切入，先过沿再对准抽屉内。',
(0,1773):'640 步已认为放入。函数 250 处理弹出风险，检查松手后退路。',
(0,1891):'320 步才改左手。函数 194 已调整落点，避免到下一整段才观察。',
(0,1604):'320 步首改后不断加点。函数 196 提前修放置。',
(2,243):'第二段才见空篮。首段检查松手相对篮口的位置。',
(2,261):'先放行再找丢失的罐。优先检查首段落点，空篮不提。',
(2,183):'首段放行，下一段准备空提。优先确认罐已经进入篮口。',
(2,8):'首改已早，却只纠结翻腕。函数只约束落点。',
(2,77):'纠正抓取高度仍空提。函数首段直指篮心。',
(3,22):'已误判双罐入盒。分别验证两罐。函数首段用了三个目标。',
(3,36):'第二罐时带起盒子。函数 160 步修正落点，先检查盒沿。',
(3,134):'第二段后才发现空抓，函数开局就改抓点和闭合。',
(3,189):'一罐已在盒中，另一罐未起。首段分别核两手抓取。',
(4,138):'原稿未对准。函数首段同时安排扫描方向和呈物位置。',
(4,942):'160 步后已空夹。函数在抓取前修位置和夹持。'}
advice={'below_table':'掉落前重新对准并稳住夹持','no_lift':'先撤手、重定位，再闭合提起','handover_or_place':'检查接收手夹稳和交接释放顺序','low_can':'闭爪前对中，核对抬罐随动','not_near_basket':'抬罐后向篮心修正，在篮内释放','transport_or_release':'定位盒沿，拆开搬运和释放','box_up':'避免误夹或带起塑料盒','first_low':'先恢复第一罐夹持','object_low':'重做物品侧抓取再对准','lost_object':'先稳住两件物品再扫码'}

def reduced(r):
 t,s=r['t'],r['seed'];k=t,s;g=group(r);h=r['hist'];v=first.get(k);f=recover.get(k)
 note=A.get(k)
 if g=='三方失败':
  assert f
  note=advice[r['stage']]+f"。教师从 {f['cut']} 步接管，{f['n']} 步成功。"
 if g!='保住':assert note
 pts=tracked[k]
 result=dict(task=labels[t],seed=s,gar=r['p'],rule=r['f'],astra=r['a'],group=g,events=r['physical']['flags'],
   calls=r['n'],steps=r['length'],first=timing(r)if timing(r)<10000 else None,
   first_divergence_from_gar=r['peers'][0][1],rule_first_divergence_from_gar=r['peers'][1][1],
   stage=stage[r['stage']] if not r['a'] else '成功',
   xyz=len(pts),halved=sum(x[4]*2<=x[3]for x in pts),
   segments=[dict(begin=b[0]['start'],moves=['收' if u['decision']=='accept'else str(u['count'])for u in b])for b in blocks(r)],
   test_first=(v['decision']if v else None),
   resolution=note or ('未干预，保留原稿' if timing(r)==10000 else '与纯 GAR 同成，复查是否值得调用'))
 return result
result=[reduced(r) for r in rows]
assert len(result)==len(tracked)==240 and sum(z['group']=='三方失败'for z in result)==len(recover)==30
f=(q/'all240-188.json')
f.write_text('[\n'+',\n'.join(json.dumps(x,ensure_ascii=False,separators=(',',':')) for x in result)+'\n]\n',encoding='utf8')
doc=['# π187 50k · 52 个失败和 9 个救回','',
'每行对应一个初景。表中每段用斜线隔开。数字是本次编辑实际给 GAR 的引导组数，“收”表示接受。首次改动按已执行的物理步数计算。末列给出排查和处置方向。成功局不使用失败阶段标签。','',
'[240 局分段统计](all240-188.json) · [三十景恢复明细](recovery188.json) · [方法和结果](cases188.md)','']
for t,i in enumerate(labels):
 doc+=['## '+i,'','|现场|结果组|物理现象|首改步|逐段审阅|处理与依据|','|---:|---|---|---:|---|---|']
 for gr in ['误改','函数救回','三方失败','救回']:
  for item in sorted((u for u in result if u['group']==gr and u['task']==i),key=lambda u:(u['stage'],u['seed'])):
   val=' / '.join('→'.join(h['moves'])for h in item['segments'])
   doc.append(f"|{item['seed']}|{gr}|{item['stage']}|{item['first']}|{val}|{item['resolution']}|")
 doc+=['']
(q/'failure-index188.md').write_text('\n'.join(doc),encoding='utf8')
for gr in ['保住','误改','函数救回','三方失败','救回']:
 z=[i for i in result if i['group']==gr]
 print(gr,len(z),sum(i['calls']for i in z),Counter(i['test_first'] for i in z),Counter(i['stage'] for i in z))
print('pilot',len(pilot),sum(z['old'] for z in pilot),sum(z['now']for z in pilot))
print('compare',[(u['seed'],u['first_divergence_from_gar'],u['rule_first_divergence_from_gar'])for u in result if u['group']=='函数救回'])
