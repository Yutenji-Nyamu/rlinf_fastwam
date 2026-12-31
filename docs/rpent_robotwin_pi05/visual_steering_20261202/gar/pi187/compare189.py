"""Compare fixed cases against their predecessors. Keep data for all seeds, including losses."""
from pathlib import Path
import json,collections,statistics
base=Path(__file__).resolve().parent
read=lambda f:json.loads((base/f).read_bytes())
TASK=['抽屉','交接','提篮','双罐','扫码']
GROUP={'harm':'原稿被改坏','rules':'仅函数通过','rescue':'旧协作救回','triple':'三方均未通过','control':'普通成功对照'}
def describe(x):
    if x['direct']:return '直'+str(x['direct'])
    if x['chosen']>=0:return '选'+str(x['chosen'])
    if x['decision']=='edit':return '改'+str(x['goals'])
    return '收'
def path(x):
    def compact(z):
        line=describe(z)
        if z['invalid']:line+='*'
        if z['executed']:line+='→'+str(z['executed'])
        return line
    return ' '.join(compact(z)for z in x['trace'])
def tables(rows,labels):
    return ['|场景|组|'+('|'.join(labels))+'|最后一版逐次决定与实际执行步数|',
            '|---|---|'+'---:|'*len(labels)+'---|']+[
        '|'+TASK[x['t']]+' '+str(x['s'])+'|'+GROUP[x['group']]+'|'+'|'.join('—' if b is None else ('过' if b else '失')+' / '+str(c) for b,c in zip(x['success'],x['calls']))+'|'+path(x)+'|'for x in rows]
def stat(rr):
    ctr=collections.Counter()
    for x in rr:
        for z in x['trace']:
            ctr[z['decision']]+=1
            if z['direct']:ctr['direct_done']+=1
            if z['invalid']:ctr['invalid']+=1
            if z['chosen']>0:ctr['earlier_nonzero']+=1
            if z['until'] and not z['direct'] and z['executed'] and z['start']+z['executed']<x['steps'] and z['executed']<160:ctr['look_again']+=1
        if any(z['direct']for z in x['trace']):ctr['direct_episodes']+=1;ctr['direct_wins']+=x['success'][-1]
        if x['calls'][-1]==10:ctr['limit']+=1
    ctr['wins']=sum(x['success'][-1]for x in rr)
    ctr['calls']=sum(x['calls'][-1]for x in rr)
    ctr['same']=sum(x['raw_max_difference']==0 for x in rr)
    return dict(ctr)
def summary():
    a=read('learn32-189.json')
    b=read('focus16-189.json')
    assert a['complete'] and b['complete']
    aa={(x['t'],x['s']):x for x in a['cases']}
    bb={(x['t'],x['s']):x for x in b['cases']}
    assert len(aa)==32 and len(bb)==16 and len(set(bb)-set(aa))==5
    for k,y in bb.items():
        for field in ('success','calls'):y[field].insert(-1,aa[k][field][-1]if k in aa else None)
    trace=['# 同一权重，不同审阅方法的逐局结果','',
           '每格给出官方判分与实际 Astra 调用数。「改 2」表示给了 2 个字段目标，收表示接受，选为取回已有稿件，直为短动作直控。箭头后是进入物理仿真的步数。星号代表接口未按原请求执行，详见 JSON。','',
           '## 32 景','']+tables(list(aa.values()),['原 3/10','上轮 6/18','任务提示及重看 3/10'])
    trace+=['','## 11 个相同难例和 5 个未用于改提示的对照','']+tables(list(bb.values()),['原 3/10','上轮 6/18','任务提示及重看','增加接触信息'])
    trace+=['','普通对照按每题在历史面板中选取三组都成功且旧审阅从未改稿的一个样例。空白列表示没有跑这一版。','',
            '[32 景](learn32-189.json) · [16 景](focus16-189.json) · [纯 Astra](direct8-189.md) · [筛选](focus-panel189.py)']
    (base/'ledger189.md').write_bytes(('\n'.join(trace)+'\n').encode('utf8'))
    for key,rows in [('32',list(aa.values())),('11a',[aa[k]for k in bb if k in aa]),('11b',[bb[k]for k in bb if k in aa]),('clean',[bb[k]for k in bb if k not in aa])]:
        print(key,stat(rows))
if __name__=='__main__':summary()
