"""Archive remaining PyTorch model_state_dict files relative to the public 46k model."""
from paired_runs_archive import *
from restore_paired_expert import undo
import zlib,mmap
from concurrent.futures import ThreadPoolExecutor
import numpy as np
REL='actor/model_state_dict/full_weights.pt'
FAST=ROOTS['drawer'].parent/'size-ranking-1207'
BASE=FAST/'eval192/action-expert-raw/step-46000'/REL
SHA='ef091d3d65f37cfb2faa3eb749dcb7c54b5d31ff8bdaa565f94fa0b99967bda4'
LINK=HUB+'/models/'+OLD+'/files/experts/blocks_ranking_size/action-expert-step46000'
def files(job):
    j=ROOTS['sorting']/job
    export={int(p.parent.name[12:]):p.parent for p in j.glob('evaluation-weights/global_step_*/inference-only.json')}
    export.update(dict(checkpoints(j)))
    if job=='action-expert-raw':
        for parent in (FAST/job,FAST/'eval192'/job):
            for p in parent.glob('*/size_policy.json'):
                if (p.parent/REL).exists():export[read(p)['step']]=p.parent
    return export
def pack(job,step,d,part,ref,items):
    path=d/REL
    folder=STAGE/part/'experts'/job/str(step)
    folder.mkdir(parents=True,exist_ok=True)
    assert path.stat().st_size==len(ref)
    meta=read(d/'size_policy.json')
    assert meta['step']==step
    meta['base_model']=meta['trained_from']='native'
    put(folder/'size_policy.json',meta)
    record=dict(job=job,step=step,reference_sha256=SHA,source=LINK,bytes=len(ref))
    with zipfile.ZipFile(path)as z:
        check(z.read("full_weights/data.pkl"))
        table=z.infolist()
        assert [(i.filename,i.file_size,i.header_offset) for i in table]==[(i.filename,i.file_size,i.header_offset) for i in items]
        record['members_sha256']=hashlib.sha256(json.dumps([(i.filename,i.file_size,i.CRC) for i in table]).encode()).hexdigest()
        # Include all changed ZIP records and central directory, plus metadata.
        spans=[]
        for idx,(i,r) in enumerate(zip(table,items)):
            if i.CRC==r.CRC and i.file_size>=65536:continue
            last=table[idx+1].header_offset if idx+1<len(items)else len(ref)
            start=i.header_offset
            if spans and start-spans[-1][1]<65536:spans[-1][1]=last
            else:spans.append([start,last])
        if spans[-1][1]!=len(ref):spans.append([z.start_dir,len(ref)])
    spans=[(a,min(a+(128<<20),b)) for p,b in spans for a in range(p,b,128<<20)]
    def process(pair):
        idx,(a,b)=pair
        with path.open('rb') as f:
            f.seek(a)
            body=f.read(b-a)
        src=ref[a:b]
        n=len(src)//4*4
        diff=np.bitwise_xor(np.frombuffer(body,np.uint8),np.frombuffer(src,np.uint8))
        shuffled=diff[:n].reshape(-1,4).T.copy().tobytes()+diff[n:].tobytes()
        assert undo(shuffled,src)==body
        blob=zlib.compress(shuffled,1)
        (folder/f'{idx:04}.bin').write_bytes(blob)
        return dict(offset=a,length=b-a,sha256=hashlib.sha256(blob).hexdigest())
    with ThreadPoolExecutor(6)as pool:record["parts"]=list(pool.map(process,enumerate(spans)))
    if step in [45000,50000]:
        h=hashlib.sha256()
        end=0
        for i,(a,b) in enumerate(spans):
            h.update(memoryview(ref)[end:a])
            h.update(undo(zlib.decompress((folder/f'{i:04}.bin').read_bytes()),ref[a:b]))
            end=b
        record['sha256']=h.hexdigest()
        assert record['sha256']==digest(path)
    put(folder/'patch.json',record)
    print("STEP",job,step,len(spans),sum(x.stat().st_size for x in folder.glob("*.bin")),flush=True)
    return {k:v for k,v in record.items() if k!='parts'}
def main():
    base=BASE.open('rb')
    ref=mmap.mmap(base.fileno(),0,access=mmap.ACCESS_READ)
    assert hashlib.sha256(ref).hexdigest()==SHA
    with zipfile.ZipFile(BASE) as z:items=z.infolist()
    a=files('action-expert-raw')
    remain=sorted((set(a)-{45000,46000,50000,5000}),reverse=True)
    groups=[('expert-finals','action-expert-raw',[45000,50000]),('expert-5k','action-expert-raw',[5000])]
    groups.extend((f'expert-{i//5:02}','action-expert-raw',remain[i:i+5])for i in range(0,len(remain),5))
    groups.extend((f'raw-{s}','raw',[s]) for s in sorted(files('raw'),reverse=True))
    todo=[]
    with ThreadPoolExecutor(1)as queue:
        for part,job,steps in groups:
            if (RECORD/'receipts'/(part+'.json')).exists():continue
            print('START',part,steps,flush=True)
            out=STAGE/part/'experts'
            out.mkdir(exist_ok=True,parents=True)
            if part=='expert-finals':
                shutil.copyfile(Path(__file__).with_name('restore_paired_expert.py'),out/'restore_paired_expert.py')
                (out/'README.md').write_text(f"""# 排序任务模型复原

动作专家与早期全量训练均保留了各步推理模型。冻结参数复用公共参考，逐张量按原始字节保存差异。包含完整推理所需的模型参数。大模型的分布式优化器和机器运行环境未收录。

1. 下载[参考目录]({LINK})中的分片和 restore_sorting_expert.py，按该目录说明得到 46k 的 full_weights.pt。SHA-256 为 {SHA}。
2. 在当前仓库下载目标目录，例如 action-expert-raw/50000。运行以下命令，安装依赖只需 NumPy。

```bash
python restore_paired_expert.py /path/to/46000/full_weights.pt action-expert-raw/50000 action-expert-raw/50000/actor/model_state_dict/full_weights.pt
```

脚本核对参考文件、各差异分片和还原后的每个张量，再写入目标。原 46k 直接使用参考文件。size_policy.json 中 native 指向本地原始基座。raw 目录是早期全参数试验，与 action-expert-raw 分开。
""",encoding="utf8")
            paths=files(job)
            index=[pack(job,s,paths[s],part,ref,items)for s in steps]
            put(out/'catalog'/(part+'.json'),index)
            todo.append(queue.submit(publish,part,"model",20))
        for t in todo:t.result()
if __name__=='__main__':main()
