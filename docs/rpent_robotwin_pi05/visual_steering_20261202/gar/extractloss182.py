"""Read GAR 182 trainer logs only. The separate frozen-prefix builder has its own logs."""
from pathlib import Path
import re,statistics,json,time,sys
def curve(job,plan):
    means={int(k):v for k,v in json.loads((job/'checkpoint-loss-history.json').read_bytes()).items()}
    series={}
    for p in sorted((job/'launches').glob('*/driver.log')):
        raw=p.read_bytes()
        for item in re.finditer(rb'\|\s*(\d+)/(\d+)\s+\[[^\r\n]*?train/loss=([.\d+eE-]+)\]',raw):
            if b'prefix_only=1' not in item[0]:
                series[int(item[1])]=float(item[3])
    stop=max(series)
    assert min(series)==1 and len(series)==stop
    means={k:v for k,v in sorted(means.items())if k<=stop}
    assert set(means)==set(range(500,max(means)+1,500))
    def mean(k,n):
        return statistics.mean(series[i] for i in range(k-n+1,k+1))
    # The progress bars round individual losses to three significant figures.
    assert max(abs(mean(k,500)/v-1) for k,v in means.items())<0.002
    steps=[[i,round(mean(i,100),10)] for i in range(100,stop+1,100)]
    ends=json.loads((plan/'draws32.json').read_bytes())['edges']
    bounds=[v for v in ends if 0<v<stop]
    return dict(asof=time.strftime('%Y-%m-%d %H:%M:%S'),loss=means,boundaries=bounds,steps=steps,
                phase=f'第 {len(bounds)+1} 段训练',last_step=stop,
                metric='loss: mean per 500 optimizer updates. steps: means per 100 rounded log values. Boundaries mark segment ends. No prefix-only batches.')
if __name__=='__main__':
    print(json.dumps(curve(Path(sys.argv[1]),Path(sys.argv[2])),ensure_ascii=False,separators=(',',':')))
