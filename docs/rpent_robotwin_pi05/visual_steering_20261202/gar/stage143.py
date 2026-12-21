"""Prepare an isolated revision from the verified v142 deployment. Originals stay intact."""
from pathlib import Path
import json, shutil, hashlib, os

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SRC=BASE/'train142'
DEST=BASE/'train143'
EVAL=BASE/'eval143'


def edit(src,pairs):
    for old,new in pairs:
        if old not in src:
            raise ValueError('v142 source mismatch: '+old)
        src=src.replace(old,new)
    return src


def write(p,s):
    compile(s,str(p),'exec')
    if p.exists():
        assert p.read_text()==s,p
    else:
        p.write_text(s)


def stage():
    assert HERE.name=='queue143' and BASE.name=='gar117'
    DEST.mkdir(exist_ok=True)
    EVAL.mkdir(exist_ok=True)
    for name in ('mix141.py','aligned141.py','pool140_index.py','label114.json','pool140d_labels.json'):
        shutil.copyfile(SRC/name,DEST/name)
    for file in (BASE/'eval142').iterdir():
        if file.is_file() and file.name!='eval142.py' and (file.suffix=='.py' or file.name in ('calibration119.json','eval142clock.npz')):
            shutil.copyfile(file,EVAL/file.name)
    old=(BASE/'eval142/eval142.py').read_text()
    # All cameras are captured before training. No tail capture after evaluation.
    write(EVAL/'eval142.py',edit(old,[('gar142-one','gar143-one'),(
        "    if args.command=='select':\n        from tail142 import finish\n        finish(args.output.resolve())\n",'')]))
    for name in ('train142.py','train142_worker.py','train142_data.py','train142_check.py','train142_resume.py'):
        txt=(SRC/name).read_text()
        for a,b in [('gar142-one','gar143-one'),('probe142','probe143'),('One142','One143'),
                    ('mix142.json','mix143.json'),('passed142.json','passed143.json'),
                    ('train142-{','train143-{')]:
            txt=txt.replace(a,b)
        if name=='train142.py':
            txt=edit(txt,[('data,key=manifest(jobs)','data,key,new_key=manifest(jobs)'),
                          ('a.recovery_key142=key','a.recovery_key142=key\n        a.addition143=new_key'),
                          ('data=cfg.actor.recovery_key142,','data=cfg.actor.recovery_key142,addition=cfg.actor.addition143,'),
                          ("r['raw']>0 and r['recovery']>0","r['raw']>0 and r['recovery']>r['added']>0")])
        if name=='train142_worker.py':
            txt=edit(txt,[('raw=0,recovery=0','raw=0,recovery=0,added=0'),
                          ("self.stats142['raw']+=count",
                           "self.stats142['raw']+=count\n        self.stats142['added']+=int((torch.as_tensor(keys)>=18823).sum())")])
        if name=='train142_data.py':
            txt=edit(txt,[('REC = 5363','REC = 5363 + 1245'),('    return body,h.hexdigest()', '''    here=Path(__file__).parent.parent
    assert json.loads(body)==json.loads((here/'train142/mix142.json').read_bytes())
    source=here/'recovery142'
    more=json.loads((source/'teachers/route142_manifest.json').read_bytes())['rows']
    assert len(rows)==89 and len(more)==19
    assert len({r['scene'] for r in more})==19 and sum(len(r['events']) for r in more)==88
    added=hashlib.sha256(json.dumps(more,sort_keys=True).encode())
    offset=0
    for i,r in enumerate(more):
        assert r['episode']==i and r['offset']==offset and r['pool']=='recovery142'
        assert r['spans'][0][0]==0 and Path(r['root'])==source/'teachers'
        offset+=r['spans'][0][1]
        added.update(hashlib.sha256((source/f'teachers/data/chunk-000/episode_{i:06d}.parquet').read_bytes()).digest())
    assert offset==1245
    return json.dumps({'all':rows+more},sort_keys=True,ensure_ascii=False),h.hexdigest(),added.hexdigest()'''),
                          ('len(rows)==89 and self.ends','len(rows)==108 and self.ends[88]==18823 and self.ends')])
        write(DEST/name,txt)
    cache=(SRC/'train142_cache.py').read_text()
    cache=edit(cache,[('new recovery-only banks','old and new recovery banks'),
                      ('def groups(ids):','''def locate(k):
    if k<RAW:return 0,k
    if k<18823:return 1,k-RAW
    return 2,k-18823


def groups(ids):'''),
                      ('((0,0),(1,RAW))','((0,0),(1,RAW),(2,18823))'),
                      ('int(x>=RAW)==bank','locate(x)[0]==bank'),
                      ('self,raw,extra','self,raw,extra,added'),
                      ('self.banks=raw,extra','self.banks=raw,extra,added'),
                      ("raw.key+'+'+extra.key","raw.key+'+'+extra.key+'+'+added.key"),
                      ('raw.initial_frames+extra.initial_frames','raw.initial_frames+extra.initial_frames+added.initial_frames'),
                      ('''self.banks[int(k>=RAW)].features[
            k if k<RAW else k-RAW,view] for k in frames''','''self.banks[b].features[i,view] for b,i in map(locate,frames)'''),
                      ('np.copyto(dest,self.banks[int(k>=RAW)].view[k if k<RAW else k-RAW])',
                       'b,i=locate(k)\n            np.copyto(dest,self.banks[b].view[i])'),
                      ('parts=[[],[]]','parts=[[],[],[]]'),
                      ('parts[int(k>=RAW)].append(((k if k<RAW else k-RAW,*key[1:]),row))',
                       'b,i=locate(k)\n            parts[b].append(((i,*key[1:]),row))'),
                      ('a,b=[bank.report()', 'a,b,c=[bank.report()'),
                      ("recovery=b,conflicts=a['conflicts']+b['conflicts']","recovery=b,added=c,conflicts=a['conflicts']+b['conflicts']+c['conflicts']"),
                      ("or b['error'],prefix_key=", "or b['error'] or c['error'],prefix_key="),
                      ("+'+'+b['prefix_key'],","+'+'+b['prefix_key']+'+'+c['prefix_key'],"),
                      ("+b['allocated_bytes'])","+b['allocated_bytes']+c['allocated_bytes'])"),
                      ('frames=REC,','frames=5363,'),
                      ('prefix.bank=Prefix(prefix.bank,extra)','''added_key=worker.cfg.actor.addition143
    added=SharedFrames(HOST_BANK,dict(frames=1245,raw=images.key,addition143=added_key))
    spec3=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec3.update(frames=1245,vision=added.key,addition143=added_key)
    third=shared.SharedPrefix(Path('/dev/shm')/f'gar-kv130-{os.getuid()}',spec3)
    prefix.bank=Prefix(prefix.bank,extra,third)'''),
                      ('Frames(images,other)','Frames(images,other,added)')])
    write(DEST/'train142_cache.py',cache)
    assert (EVAL/'eval142clock.npz').is_file()
    print('staged 143',flush=True)


if __name__=='__main__':stage()
