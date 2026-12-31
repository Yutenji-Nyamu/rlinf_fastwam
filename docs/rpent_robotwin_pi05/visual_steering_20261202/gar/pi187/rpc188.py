"""Drop-in emit/fetch for the native RPent worker. Each response is bound to a digest of the observation."""
target=Path(root)
spool=Path(channel)
history=[]
received=None
started=time.monotonic()
def emit(**kw):
    global received
    if received is not None:
        history.append(dict(decision=received['answer'],receipt=kw['receipt'],stats=received['stats'],steps=kw['steps']))
        received=None
    if kw['kind']=='done':
        if kw['native_success'] is not None:
            result=dict(t=scene['t'],s=scene['s'],steps=kw['steps'],calls=len(history),success=kw['native_success'],
                        elapsed_s=time.monotonic()-started,history=history,source=kw['source'])
            tmp=target/'result.tmp'
            tmp.write_text(json.dumps(result,default=safe,allow_nan=False))
            tmp.replace(target/'result.json')
        return
    assert kw['kind']=='observation' and kw['binding_verified'] and len(kw['images'])==3
    body=dict(kind='native188',scene=scene,obs=kw,trace=history[-14:])
    body['obs'].pop('source',None)
    data=json.dumps(body,default=safe,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    h=hashlib.sha256(data).hexdigest()
    global path
    path=spool/(str(scene['t'])+'-'+str(scene['s'])+'-pi.'+h+'.query')
    if not path.exists():
        tmp=path.with_suffix('.incoming')
        tmp.write_bytes(data);tmp.replace(path)
def fetch(n,unused):
    global received
    assert n==len(history)+1
    ans=path.with_suffix('.answer')
    begin=time.monotonic()
    while not ans.exists():
        beat=spool/'pc-pi'
        if not beat.exists() or time.time()-beat.stat().st_mtime>180 or time.monotonic()-begin>900:return None
        time.sleep(.5)
    received=json.loads(ans.read_bytes())
    assert received['input_sha']==path.name.split('.')[1]
    c=received['answer']['call']
    check_call(c)
    return c
