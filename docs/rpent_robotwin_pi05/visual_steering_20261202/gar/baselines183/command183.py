"""Translate two distinct action protocols. Never run model-generated Python."""
import ast,json,re,math
import numpy as np
from tools183 import link,angles,route,merge,observe,pear_state,pear_pose,measured

ARMS=('left','right')
KEYS=('x','y','z','roll','pitch','yaw')
def gap(x):
    if x is None:return None
    if isinstance(x,str):
        return {'open':1.,'close':0.,'closed':0.}[x.lower()]
    x=float(x)
    if not np.isfinite(x) or not -.01<=x<=1.01:raise ValueError('opening')
    return x
def vec(x):
    y=np.asarray(x,dtype=float)
    if y.shape!=(3,) or not np.isfinite(y).all():raise ValueError('xyz')
    return y

def fast_call(arms,q,method,arm=None,xyz=None,by=None,pitch=None,yaw=None,roll=None,grip=None,
              path='auto',dry_run=False,opening=None,n=None,speed=1.):
    if dry_run:raise ValueError('dry run requested')
    if method=='wait':
        ticks=int(n if n is not None else arm)
        if not 0<ticks<=200:raise ValueError('wait out of range')
        return np.tile(q.reshape(1,-1),(ticks,1))
    i=ARMS.index(arm)
    q=q.reshape(2,7)
    if method=='gripper':
        op=gap(xyz if opening is None else opening)
        if op is None:op=gap(grip)
        if op is None:raise ValueError('opening required')
        tape=route(arms[i],q[i],opening=op,speed=speed)
    elif method=='goto':
        cur,r,g=observe(arms[i],q[i])
        position=vec(xyz) if xyz is not None else cur
        if by is not None:position=position+vec(by)
        a=[float(v if v is not None else old)for v,old in zip((pitch,yaw,roll),angles(r))]
        if path not in ('line','swing','auto'):raise ValueError('path')
        if not np.isfinite(a).all() or max(map(abs,a))>720:raise ValueError('rotation')
        if np.linalg.norm(position-cur)>.85:raise ValueError('outside workspace')
        tape=route(arms[i],q[i],position,link(*a),gap(grip),path,speed)
    else:raise ValueError('unsupported method')
    return merge(q,{i:tape},3)

def pear_dict(values):
    parts={};grips={}
    for i,s in enumerate(ARMS):
        parts[s+'_arm']={k:round(float(v),1 if j<3 else 2)for j,(k,v)in enumerate(zip(KEYS,values[i,:6]))}
        grips[s+'_gripper']={'width':round(float(values[i,-1]),1)}
    return dict(**parts,**grips)
def pear_values(poses):
    return np.stack([pear_state(*p)for p in poses])
def pear_call(arms,q,readings,delta,speed=1.):
    plans={}
    q=q.reshape(2,7)
    if set(delta)!=set(pear_dict(readings)):raise ValueError('expected two arms and two grippers')
    for i,s in enumerate(ARMS):
        x=delta[s+'_arm'];width=delta[s+'_gripper']['width']
        d=np.array([*(x[k]for k in KEYS),width],float)
        if not np.isfinite(d).all() or np.linalg.norm(d[:3])>85 or np.max(abs(d[3:6]))>6.5 or abs(d[6])>12:
            raise ValueError('invalid PEAR delta')
        if max(abs(d))<1e-6:continue
        p,r,grip=pear_pose(readings[i]+d)
        if abs(d[6])<.001:grip=None
        if max(abs(d[:6]))<1e-6:p=r=None
        plans[i]=route(arms[i],q[i],p,r,grip,speed=speed)
    if not plans:raise ValueError('unchanged state')
    return merge(q,plans,3)

def arguments(statement,context):
    # Only literal values and arithmetic. No objects, imports, loops, network, or eval.
    def one(node):
        if isinstance(node,ast.Constant) and type(node.value) in (str,float,int,bool,type(None)):return node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -float(one(node.operand))
        if isinstance(node,(ast.List,ast.Tuple)) and len(node.elts)<=4:return [one(t)for t in node.elts]
        if isinstance(node,ast.Name)and node.id in context:return context[node.id]
        if isinstance(node,ast.BinOp):
            a,b=np.asarray(one(node.left),float),np.asarray(one(node.right),float)
            f={ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.Div:np.divide}[type(node.op)]
            return f(a,b).tolist()
        raise ValueError('only literals, coordinates and arithmetic supported')
    if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
        context[statement.targets[0].id]=one(statement.value)
        return None
    if not isinstance(statement,ast.Expr)or not isinstance(statement.value,ast.Call):raise ValueError('expected a tool call')
    item=statement.value
    if isinstance(item.func,ast.Name)and item.func.id=='print' and len(item.args)==1 and isinstance(item.args[0],ast.Call):
        item=item.args[0]
    if not(isinstance(item.func,ast.Attribute)and isinstance(item.func.value,ast.Name)and item.func.value.id=='robot'
           and item.func.attr in ('goto','gripper','wait','look','state')):raise ValueError('unsupported tool')
    return item.func.attr,[one(n) for n in item.args],{kw.arg:one(kw.value)for kw in item.keywords}
def parse_code(text,context=None):
    env={} if context is None else context.copy()
    if len(text)>24000:raise ValueError('too long')
    chunks=re.findall(r'<' + r'parameter=code>\s*(.*?)\s*</parameter>',text,re.S)
    if not chunks:chunks=re.findall(r'(?is)'+'\x60'*3+r'(?:python|py)?\s*(.*?)'+'\x60'*3,text)
    source='\n'.join(chunks) if chunks else text
    # The RL interface uses text containing one JSON payload. The upstream
    # runtime and some model servers may return XML or unwrapped Python instead.
    msgs=re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)
    if len(msgs)>1:raise ValueError('only one tool call per reply')
    payload=msgs[0] if msgs else text.strip()
    if not msgs and '<tool_call>' in text:
        body=text.split('<tool_call>',1)[-1].lstrip()
        if body.startswith('{'):
            # A complete motion JSON may be followed by a malformed XML delimiter.
            # Only recover a complete JSON object with no second call or text.
            _,end=json.JSONDecoder().raw_decode(body)
            if not re.fullmatch(r'(?:\s*</parameter>)*\s*',body[end:]):
                raise ValueError('unexpected suffix after tool arguments')
            payload=body[:end]
    if payload.startswith('{'):
        spec=json.loads(payload)
        if not isinstance(spec,dict)or spec.get('name')!='python':raise ValueError('expected python motion call')
        obj=spec['arguments']
        if not isinstance(obj,dict)or set(obj)!={'code'}or not isinstance(obj['code'],str):
            raise ValueError('expected one code string')
        source=obj['code']
    tree=ast.parse(source.strip())
    if sum(1 for _ in ast.walk(tree))>1000:raise ValueError('too many nodes')
    result=[]
    for stmt in tree.body:
        call=arguments(stmt,env)
        if call:result.append(call)
    if not result or len(result)>24:raise ValueError('invalid number of commands')
    return result

def parse_delta(text):
    blocks=re.findall(r'\x60{3}json\s*(.*?)\x60{3}',text,re.S|re.I)
    src=blocks[-1] if blocks else text.strip()
    data=json.loads(src)
    schema=pear_dict(np.zeros((2,7)))
    if not isinstance(data,dict)or data.keys()!=schema.keys():raise ValueError('expected four parts')
    for part,fields in schema.items():
        val=data[part]
        if not isinstance(val,dict)or val.keys()!=fields.keys()or not all(type(x) in (float,int) and math.isfinite(x)for x in val.values()):
            raise ValueError('expected finite numbers for '+part)
    return data
