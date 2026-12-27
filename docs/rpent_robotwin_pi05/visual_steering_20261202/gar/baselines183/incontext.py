"""Optional in-context example from a different physically verified reset."""
import json
from command183 import parse_code

def fast_message(cmds):
    lines=[]
    for method,args,kw in cmds:
        assert method in ('goto','gripper','wait')
        body=', '.join([repr(x)for x in args]+[k+'='+repr(v)for k,v in kw.items()])
        lines.append('robot.'+method+'('+body+')')
    value=json.dumps({'name':'python','arguments':{'code':'\n'.join(lines)}})
    text='<tool_call>'+value+'</tool_call>'
    assert json.loads(json.dumps(parse_code(text)))==json.loads(json.dumps(cmds))
    return text

def demonstration(root,kind,current):
    f=root/'full-340'
    info=json.loads((f/'result.json').read_text())
    assert current!=info['seed']==340
    assert info['stable'] and info['success'] and info['model']=='none'
    assert info['diagnostic']=='map-'+kind
    items=[json.loads(line)for line in (f/'events.jsonl').read_text().splitlines()]
    if kind=='fast':
        txt=fast_message([u['cmd'] for u in items])
    else:
        brief=[]
        for x in items:
            part={k:v for k,v in x['cmd'].items()if any(v.values())}
            brief.append([x['item'],part])
        txt=json.dumps(brief,separators=(',',':'))
    return ('\nA successful example from a DIFFERENT table layout. Only its method transfers. '
            'Its bar and cube are elsewhere. Do not reuse its numbers.\n'+txt+
            '\nEnd example. Use the CURRENT measurements and latest robot state in the user message.\n')
