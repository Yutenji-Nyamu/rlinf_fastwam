from pathlib import Path
import json,sys
src, dst=map(Path,sys.argv[1:])
tree=json.loads(src.read_bytes())
assert len(tree)==16
for sid,rows in tree.items():
    assert [r["k"] for r in rows]==list(range(5))
    for row in rows:
        for key in ('actual','phases','lowest','joint'):
            row.pop(key,None)
        row["goals"]=[g[:3] for g in row["goals"]]

        row["frames"].pop('150',None)
        row["frames"].pop('300',None)
t=Path(__file__).with_name("gallery136.template.html").read_text(encoding="utf8")
dst.write_text(t.replace("__DATA__",json.dumps(tree,separators=(',',':'))),encoding="utf8")
print(len(tree),dst.stat().st_size)
