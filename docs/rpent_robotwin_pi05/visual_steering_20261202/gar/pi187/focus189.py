"""Use actual image feedback after contact and compare generated drafts. No world state."""
from pathlib import Path
import numpy as np
# Authored from the paired challenge. Caller supplies a task index, never a scene identifier.
TIPS=[
    '已经拉开、左手还夹着物品时，选越沿后松手前的一步停下看实物。明确尚未过沿才改高度。不要把单个像素的偏差当抓空。',
    '先看左手张开时第一次下探的最低点。若先贴桌横扫、抬起数厘米才夹紧，等抬起再看已经晚了。可在下探前几步停下再对准，或先改接近点。已对准别推迟闭合。',
    '抓罐对准就保留。检查手腕翻转会不会把罐底甩出篮沿，看罐底而非手腕。位置不明就松手前重看，别用降落点改写前段抓取。',
    '遇到两罐同抓，先执行到两爪提离桌面一点，看两罐是否分别跟手，再决定是否继续。不要等第一罐放完才查第二手。',
    '改一只手也会重画另一手，先保住双持。两手都拿稳就看扫码面和朝向，别为投影位置重抓。']
def added(plan,t):
    from pack187 import pose
    extra=[]
    for i,name in enumerate(['左','右']):
        a=plan.reshape(160,2,7)[:,i]
        ids=np.flatnonzero((a[1:,6]<.5)&(a[:-1,6]>=.5))+1
        if not len(ids):continue
        k=ids[0]
        aa=[pose(i,a[j])[0] for j in [max(k-6,0),k,min(k+16,159)]]
        dx,dy,dz=np.round((aa[1]-aa[0])*1000).astype(int)
        rise=round((aa[2][2]-aa[1][2])*1000)
        if i==0 and t==1:
            # Measure the low approach before closure. Completion cannot be seen from this field.
            path=np.array([pose(i,a[j])[0]for j in range(k+1)])
            lo=int(path[:,2].argmin())
            xy=round(np.linalg.norm(path[k,:2]-path[lo,:2])*1000)
            up=round((path[k,2]-path[lo,2])*1000)
            extra.append(f'左手合爪前最低点第{lo+1}步，开度{a[lo,6]:.2f}，到合爪时已横移{xy}、上抬{up}。')
        extra.append(f'{name}爪{k+1}步合。前6步位移({dx},{dy},{dz})，后16步升{rise}。')
    return '本次按以下接触判断。'+TIPS[t]+('单位毫米，以下是夹爪计划，不能据此认定已抓住。'+''.join(extra) if extra else '')
