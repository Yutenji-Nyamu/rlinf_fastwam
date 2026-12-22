"""Explore removal of padded queries in aligned blocks, strictly CPU and at fixed K/V, mask and noise."""
from pathlib import Path
src=(Path(__file__).resolve().parent/'cpu151.py').read_text()
wrapper="""
    from gar_cache124 import cached_forward
    import inspect,time
    original=inspect.getsource(cached_forward)
    def with_padding(rows):
        assert 50<=rows<=1018
        if rows==1018:return cached_forward
        body=original.replace('mask = attention_mask if full else attention_mask[..., n:, :]',
                              f'mask = attention_mask[..., -{rows}:, :]')
        body=body.replace('(0, 0, n, 0)',f'(0, 0, {rows-50}, 0)')
        assert body!=original and f'-{rows}:' in body
        ns=dict(cached_forward.__globals__)
        exec(compile(body,'trimmed-queries','exec'),ns)
        return ns['cached_forward']
"""
src=src.replace("    from gar_cache124 import cached_forward",wrapper)
src=src.replace("    def attempt(skip):","    def attempt(rows):\n        skip=True;cached_forward=with_padding(rows)")
probe="""
    t=time.perf_counter()
    a,ga,c,xa=attempt(1018)
    table=[]
    for rows in [50,122,250,506,1018]:
        b,gb,d,xb=attempt(rows)
        assert set(ga)==set(gb) and c==d and xa==xb
        delta=[k for k in ga if ga[k]!=gb[k]]
        result=dict(rows=rows,checked=len(ga),different=len(delta),first=delta[:1],
                    max_abs_error_change=float((a-b).abs().max()),errors_equal=torch.equal(a,b),
                    loss=float(b[...,:14].mean()))
        print('trim',result,flush=True)
        table.append(result)
        (here/'short151.json').write_text(json.dumps(table,indent=1))
    assert not table[-1]['different'] and table[-1]['errors_equal']
"""
src=src[:src.index("    a,ga,c,xa=attempt(False)")] + probe + src[src.index('trial="""'):]
exec(compile(src,'short151','exec'))
