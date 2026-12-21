"""CPU-only, two official start frames, two teacher noise replicas, native worker forward."""
from targets140 import *
from student140 import forward
from mix140 import split
import tempfile

def run(config,teacher):
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(140)
    with tempfile.TemporaryDirectory() as tmp:
        net,batch,bank=generate(OmegaConf.load(config),teacher,Path(tmp)/'targets.pt',torch.device('cpu'),2,True)
        goals=choose(bank,batch,0)
        obs,actions,lengths,_=batch
        # SequentialFrames uses dummy lengths. Compare full and partial windows for the loss.
        lengths=torch.tensor((50,14))
        net.action_out_proj.weight.requires_grad_(True)
        selector=split(len(lengths),1,500,140,'cpu')
        assert torch.equal(selector,split(len(lengths),1,500,140,'cpu'))
        value=forward(net,(obs,torch.as_tensor(actions),lengths,(*goals,selector)))
        value.backward()
        grad=net.action_out_proj.weight.grad.norm()
        assert torch.isfinite(value) and torch.isfinite(grad) and grad>0
        print('STUDENT140',float(value.detach()),float(grad))
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
