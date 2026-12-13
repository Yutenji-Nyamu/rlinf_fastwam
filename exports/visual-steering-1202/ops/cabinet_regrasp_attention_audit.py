"""CPU check of a single attention head. No policy data or CUDA context required."""
import json
import torch
from torch.autograd.graph import saved_tensors_hooks


def compare(seed, length=2042, width=256):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    def sample():
        return torch.randn((1, length, width), generator=gen, dtype=torch.bfloat16)
    tensors = [sample() for _ in range(3)]
    upstream = sample()
    # Exercise fully masked text padding and the image/language to action boundary.
    valid = torch.arange(length)
    padding = (valid >= 1380) & (valid < 1480)
    visible = (valid[:, None] >= 1480) | (valid[None, :] < 1480)
    visible &= ~padding[:, None] & ~padding[None, :]
    mask = torch.where(visible, 0.0, -2.3819763e38)
    def run(recast):
        q, k, v = [x.detach().requires_grad_(True) for x in tensors]
        p = torch.softmax((q @ k.transpose(1, 2)) * (width ** -0.5) + mask, -1, dtype=torch.float32)
        h = p.bfloat16()
        used = []
        def pack(x):
            if x.data_ptr() == h.data_ptr() and x.shape == h.shape:
                used.append(x.nbytes)
                if recast:
                    return (True, p.detach())
            return (False, x.detach())
        def unpack(saved):
            flag, x = saved
            return x.bfloat16() if flag else x
        with saved_tensors_hooks(pack, unpack):
            out = h @ v
        assert used == [length * length * 2]
        del h
        out.backward(upstream)
        return (out.detach(), q.grad, k.grad, v.grad)
    ref, candidate = run(False), run(True)
    equal = [torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(ref, candidate)]
    assert all(equal)
    return dict(seed=seed, equal_output_q_k_v=equal)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test = [compare(seed) for seed in (48, 296)]
    gib = 16*8*2042*2042/(2**30)
    print(json.dumps(dict(test=test, torch_version=str(torch.__version__), layer_bf16_gib=gib*2,
                          six_layer_bf16_gib=gib*12, forward_fp32_write_read_gib=gib*8*30,
                          backward_fp32_write_read_gib=gib*8*18, shape=[1,2042,256])))
