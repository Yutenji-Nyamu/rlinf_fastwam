"""Build a single offline HTML with the original and recovery observations."""
import json
import sys
from pathlib import Path

WHY={
877:("魔方","第 27 步左指就碰到魔方，闭爪前已经翻面，接手时水平偏了 11.7 厘米。","按翻转后的朝上面抓。官方放置时两臂互相干扰，改用实测的手爪与物体偏移，把魔方移到抽屉上方再下放。"),
964:("魔方","魔方被推到把手下方。左腕图能看到把手横在手指前方，两指能碰到魔方，提手时魔方却仍停在桌面。","左手斜抓魔方后为右手让开把手，拉开抽屉再抬高、放入。"),
1008:("面包","面包在第 50 步仍在滚，接手时已偏了 25.1 厘米。抢着抓会扑空，抓起后直线搬运还会碰柜子侧板。","右手先拉抽屉，等面包停稳后从上方抓。绕开侧板再放，避免停在目标外 18 厘米处就松手。"),
1242:("纸牌","第 39 步先碰到纸牌，闭爪前就推偏并翻面，原抓点转到了下面。","以牌盒当前最窄的横向边确定抓取方向，提起后根据当前夹持偏移找到可达的放置位置。"),
1176:("纸牌","到第 50 步，纸牌已经平移 9.7 厘米。原手爪随后碰到牌盒，提手时牌盒没跟上。","重抓后拉开抽屉，转腕并从柜体前侧进入。"),
929:("鼠标","左手闭合后还有双指接触。到第 200 步手已抬高 16.1 厘米，鼠标仍贴着桌面。","抽屉已经拉开约 16 厘米，右手保持。左手张开，重新夹住鼠标，提起后把它放入。"),
1681:("纸牌","纸牌翻面，双指接触一直持续到第 185 步。手抬高 14.5 厘米，物品只高约 2 厘米。","保留已经打开的抽屉。按牌盒当前的朝上面重抓并核对实际抬升。"),
1895:("纸牌","两指间歇接触，最后没有夹住。到第 200 步左手已抬高 16.9 厘米，牌盒仍在桌上。","右手保持已开抽屉，左手对准偏移后的牌盒重抓。")}
LEX=dict(release='松爪',withdraw='撤手',home='回位',regrasp='重抓',handle='握把',pull='拉',lift='抬起',
         above='移入',lower='下放',place='放置',lane='绕行',clear_bar='让位',away='移开')

def render(records,report,destination):
    meta={r['seed']:r for r in report['cases']}
    for r in records:
        seed=r['seed']
        r['name'],r['why'],r['note']=WHY[seed]
        r["rise"]=round(meta[seed]["lift_m"]*100,1)
        r["trace"]=" → ".join(f"{LEX.get(s['stage'],s['stage'])} {s['stop']}" for s in r['stages'])
        span=meta[seed]['span']
        r["mask"]=(f"正监督取第 {span[0]} 至 {span[1]-1} 步，按从 0 开始的动作编号计。原策略前段和教师放置段随完整轨迹保存。"
                   if span else "未通过官方终局，本轮未进入训练。")
        if not r["success"]:r["note"]="这次重试尚未通过完整任务，图中为留存的最近一次尝试。"
    records.sort(key=lambda r:(r["prefix"],r['seed']))
    tpl=Path(__file__).with_name('cabinet_regrasp_view.html').read_text(encoding='utf8')
    destination.write_text(tpl.replace('@@DATA@@',json.dumps(records,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')


if __name__=="__main__":
    render(json.loads(Path(sys.argv[1]).read_bytes()),json.loads(Path(sys.argv[2]).read_bytes()),Path(sys.argv[3]))
