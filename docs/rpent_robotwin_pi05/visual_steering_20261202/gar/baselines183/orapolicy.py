"""Use Ora's released camera ordering, normalization, action prefix and five-slot FSQ."""
from pathlib import Path
import time,os,json
import numpy as np
import torch
from PIL import Image
from oracodec import absolute,mat,recover,OraCodec,read

CAMERAS=('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')
class Inputs:
    def __init__(self,root):
        from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg as Config
        from ora.models.qwen3_5_action.adapter import Qwen3_5ActionModelAdapter as Adapter
        root=Path(root)
        cfg=Config(**Config.resolve_checkpoint_artifacts(root,read(root/'ora_config.json')))
        self.adapter=Adapter(cfg)
        self.proc=self.adapter.processor
        self.codec=OraCodec(root)
        self.anchor=torch.nn.Linear(1,1,bias=False)
        self.base=self.codec.base
        assert self.base==self.adapter._base_tokenizer_len
        assert self.codec.cfg['action_tokenizer']['expected_slot_offsets']==[0]*5
        assert self.codec.cfg['action_tokenizer']['expected_slot_sizes']==[4096]*5

    def encode(self,rgb,tcp,text):
        from ora.data.types import BaseObservation,Message,TextContent,ImageContent,RobotStateContent
        content=[]
        for key,x in zip(CAMERAS,rgb,strict=True):
            content.extend([TextContent(type='text',text=key+': '),ImageContent(type='image',image=Image.fromarray(x),key=key)])
        state=absolute(tcp,os.environ.get("ORA_RIG","yam"))
        assert state.shape==(20,) and np.isfinite(state).all()
        content.append(RobotStateContent(type='robot_state',state=torch.tensor(state),stats=self.codec.stats['state']))
        if text:content.append(TextContent(type='text',text=text))
        obs=BaseObservation(kind='vla',messages=[Message(role='user',content=content)])
        obs.metadata['enable_thinking']=True
        data,n=self.adapter._prepare_decode_inputs(obs,self.anchor,enable_thinking=True,is_action_generation=True)
        assert n==data['input_ids'].shape[1]
        return data

    def raw(self,anchor,ids):
        ids=np.asarray(ids,dtype=int).reshape(1,5)
        decoded=self.codec.decode(ids)
        return recover(anchor[None,None],decoded)[0]

def tensor_batch(items,device):
    ids=torch.cat([x['input_ids'] for x in items],dim=0)
    return {k:torch.cat([x[k]for x in items],dim=0).to(device)for k in items[0] if items[0][k] is not None}

def load_weights(path,device):
    from transformers import Qwen3_5ForConditionalGeneration
    t=time.monotonic()
    m,info=Qwen3_5ForConditionalGeneration.from_pretrained(
        path,dtype=torch.bfloat16,local_files_only=True,device_map={'':device},
        attn_implementation='sdpa',output_loading_info=True)
    print('loaded',device,round(time.monotonic()-t,2),{k:len(v)for k,v in info.items()if v},flush=True)
    for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']:
        if info.get(k):raise RuntimeError(k+': '+str(list(info[k])[:5]))
    return m.eval()

def cropped_logits(net,base):
    # The decision to decode actions is supplied by the client, as in action-only serving.
    # Avoid the unused text rows, preserving full token IDs in the embeddings.
    head=net.lm_head
    assert head.bias is None and head.weight.shape[0]>=base+4096
    text_rows=head.weight.data
    net.lm_head=torch.nn.Linear(text_rows.shape[1],4096,bias=False,dtype=text_rows.dtype,device='meta')
    net.lm_head.weight=torch.nn.Parameter(text_rows[base:base+4096],requires_grad=False)
    return net

@torch.inference_mode()
def predict(model,obs,base,device):
    feed=tensor_batch([obs],device)
    prompt=feed['input_ids'].shape[-1]
    cache=None
    ids=[];logits=[]
    for i in range(5):
        y=model(**feed,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=y.past_key_values
        scores=y.logits[:,-1].float()
        assert scores.shape[-1]==4096
        choice=scores.argmax(-1,keepdim=True)
        ids.append(choice);logits.append(scores)
        feed=dict(input_ids=choice+base)
    return torch.cat(ids,dim=1)[0].cpu().numpy(),torch.cat(logits).cpu().numpy()

def inspect(path,cal):
    from transformers import AutoConfig,Qwen3_5ForConditionalGeneration
    path=Path(path);pi=Inputs(path)
    f=np.load(cal/'inputs/0.npz');z=np.load(cal/'paired/0-reference.npz')
    data=pi.encode(f['rgb'],z['tcp'][0],str(f['text']))
    print({k:(tuple(x.shape),str(x.dtype))for k,x in data.items() if x is not None})
    ids=data['input_ids'][0].tolist()
    print(pi.proc.tokenizer.decode(ids[-105:])[-355:])
    cfg=AutoConfig.from_pretrained(path)
    with torch.device('meta'):model=Qwen3_5ForConditionalGeneration(cfg)
    sf=path/'model.safetensors'
    if not sf.is_file():sf=sf.with_suffix('.safetensors.part')
    with sf.open('rb')as fp:
        n=int.from_bytes(fp.read(8),'little')
        assert 0<n<2000000
        keys=json.loads(fp.read(n))
    d={k:list(v.shape)for k,v in model.state_dict().items()}
    wrong=[k for k in keys if k!='__metadata__'and keys[k]['shape']!=d.get(k)]
    print(len(d),'missing',list(set(d)-keys.keys())[:8],'mismatch',wrong[:8])
    crop=cropped_logits(model,pi.base)
    print('head',tuple(crop.lm_head.weight.shape))
    ids=np.load(cal/'round/0_1.00_binary.npz')['ids']
    assert np.allclose(pi.codec.codec.decode(ids[0].tolist()),pi.codec.codec.codec.decode_policy_tokens(torch.as_tensor(ids[:1],dtype=torch.long))[0].detach().numpy(),atol=1e-5)
    print(pi.raw(z['tcp'][0],ids[0]).shape,'verified')
if __name__=='__main__':
    import sys
    inspect(*map(Path,sys.argv[1:3]))
