"""Rebuild or compare the pinned task inputs without modifying a running experiment."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[4]/'ops'))
from screen181 import language,read,digest,save
P=D.parents[4]/'public'
def check(path,expected):
    if path.exists():assert read(path)==expected,path
    else:save(path,expected)
sources=read(Path(sys.argv[1]))['sources']
start=['put_object_cabinet','handover_block','place_can_basket','place_cans_plasticbox','scan_object','place_bread_basket','blocks_ranking_size']
order=start+[s['name'] for s in sources if s['name'] not in start]
assert len(set(order))==len(order)==50
check(D/'order.json',order)
for src in sources:
 task=src['name'];fd=D/'tasks'/task
 rows=language(src);check(fd/'training.json',rows)
 if task in ('put_object_cabinet','blocks_ranking_size'):
  bank=read(P/('cabinet-train-origin192-v1.json' if task=='put_object_cabinet' else 'size-train-origin192-v1.json'))
  assert bank['task']==task and digest(bank['by_seed'])==bank['sha256']
  check(fd/'bank.json',bank)

print(len(order),"tasks, 50 canonical seeds each")
