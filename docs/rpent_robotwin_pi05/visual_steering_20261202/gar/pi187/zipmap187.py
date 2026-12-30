"""Map all 76 previous mark-only groups to the ModelScope receipt by checkpoint and configuration."""
from pathlib import Path
import re,collections,json
R=Path(__file__).resolve().parent
M=R.parent
get=lambda f:json.loads(f.read_bytes())
style={5:'normal-1',6:'fast-1',7:'careful-1',8:'lift_high-1',9:'untagged-0',10:'fast-1.5',11:'careful-1.5',12:'lift_high-1.5',13:'fast-2',14:'careful-2',15:'lift_high-2'}
def collect():
    local=get(R/'archive-check-local.json')
    remote=get(R/'archive-check-remote.json')
    run143=get(M/'eval-published146.json')
    a,b=[get(M/(k+'.json'))for k in ('archived154','archived163')]
    runs={'143':(run143['prefix'],{r['file']:r for r in run143['groups']}),'149A':(b['version'],b['groups']),'152':(a['version'],a['groups']),'154':(b['version'],b['groups'])}
    uses=set();details=[];types=collections.Counter()
    for tag,v in local['groups'].items():
        parent,table=runs[tag]
        types.update(v['by_type'])
        for item in v['groups']:
            mode,step=re.search('one-(.*?)-(\\d{5})-',item['key']).groups()
            if tag=='143':name=step+'-'+mode
            elif tag=='149A':name='A-'+step+'-'+mode.replace('guided-','').replace('legacy-planner','legacy')
            else:
                k=int(re.match('style(\\d+)-',item['key'])[1])
                name='extension-'+step+'-'+style[k] if tag=='154'else step+'-'+str(k)+'-'+style[k]+(''if '.'in style[k]else '.0')
            name+='.zip';r=table[name]
            assert item['seeds']==r.get('episodes',r.get('n'))==192 and not r.get('degraded')
            full=parent+'/'+name
            ref=remote['found'][full]
            assert full not in uses and ref['match'] and ref['size']>0
            uses.add(full)
            details.append(dict(run=tag,archive=full,sha256=ref['digest'],bytes=ref['size'],local_bytes=item['size'],seed_count=item['seeds'],files=item['files'],index_files=r['files']))
    assert len(details)==76
    return dict(groups=details,by_type=types,opened=local['open_by_self'],matches=len(uses),marked_only=True)
if __name__=='__main__':print(json.dumps(collect()))