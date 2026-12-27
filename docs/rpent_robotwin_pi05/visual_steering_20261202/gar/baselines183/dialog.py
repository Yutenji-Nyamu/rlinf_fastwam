"""Isolated transformers worker. Only numeric commands go to the simulator."""
from pathlib import Path
import sys,time,os,json
import numpy as np
from PIL import Image
import torch

def make_messages(system,exchanges):
    out=[{'role':'system','content':system}]
    for req in exchanges:
        content=[{'type':'text','text':req['request']}]
        if req.get('obs'):
            x=np.load(req['obs'],allow_pickle=False)['rgb']
            for name,im in zip(('head','left_wrist','right_wrist'),x,strict=True):
                content.extend([{'type':'text','text':f'[{name}]'},{'type':'image','image':Image.fromarray(im)}])
        out.append({'role':'user','content':content})
        if 'answer' in req:out.append({'role':'assistant','content':req['answer']})
    return out

def tokenize(proc,messages,effort='off'):
    return proc.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=effort!='off',
         reasoning_effort='low' if effort=='off' else effort,
         return_tensors='pt',return_dict=True)
class Chat:
    def __init__(self,w,device,prepare=True):
        from transformers import AutoProcessor
        self.device=device
        self.proc=AutoProcessor.from_pretrained(w,local_files_only=True)
        if prepare:
            from orapolicy import load_weights
            self.net=load_weights(w,device)
    @torch.inference_mode()
    def respond(self,data):
        t=time.monotonic()
        messages=make_messages(data['system'],data['turns'])
        effort=data.get('effort','off')
        batch=tokenize(self.proc,messages,effort).to(self.device)
        n=batch['input_ids'].shape[1]
        assert n<15000
        options={'max_new_tokens':data['limit'],'use_cache':True,'do_sample':False,'temperature':None,'top_p':None,'top_k':None}
        if data.get('sample'):
            torch.manual_seed(data['sample'])
            options.update(do_sample=True,temperature=.35,top_p=.93,top_k=20)
        from transformers import StoppingCriteria
        tools='<tool_call>' in data['system']
        decoder=self.proc.tokenizer
        class Count(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                count=input_ids.shape[-1]-n
                if count==1 or count%128==0:
                    print('emitted',count,'of',data['limit'],'elapsed_s',round(time.monotonic()-t,1),flush=True)
                if tools and count%10==0:
                    tail=decoder.decode(input_ids[0,max(n,n+count-32):].tolist(),skip_special_tokens=False)
                    if '</tool_call>' in tail or '</parameter>\n</parameter>' in tail:return True
                return False
        output=self.net.generate(**batch,**options,stopping_criteria=[Count()])[0,n:].cpu()
        # Retain the final answer only. Reject truncated generations with no action.
        ids=output.tolist()
        end=self.proc.tokenizer.encode('</think>',add_special_tokens=False)
        for i in range(len(ids)-len(end),-1,-1):
            if ids[i:i+len(end)]==end:
                ids=ids[i+len(end):];break
        else:
            if effort!='off':ids=[]
        answer=self.proc.tokenizer.decode(ids,skip_special_tokens=False).split('<|im_end|>')[0].split('<|endoftext|>')[0].strip()
        return dict(answer=answer,n_in=n,n_out=len(output),sec=round(time.monotonic()-t,3))

def run(path,device):
    chat=Chat(path,device)
    print('READY183',flush=True)
    for line in sys.stdin:
        obj=json.loads(line)
        result=chat.respond(obj)
        print('ANS183 '+json.dumps(result),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
