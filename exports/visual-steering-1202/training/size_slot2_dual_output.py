"""Double-slot BF16 attention and RMSNorm trials. PyTorch 2.11 on H100."""
from functools import lru_cache
import torch
import triton
import triton.language as tl


@triton.jit
def _fork(x, grad, w, inv, dx, term, WIDTH: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * N + tl.arange(0, N)
    g = tl.load(grad + i).to(tl.float32)
    q = tl.load(w + (i % WIDTH)).to(tl.float32)
    u = g * (1.0 + q)
    a = tl.load(x + i).to(tl.float32)
    r = tl.load(inv + i // WIDTH).to(tl.float32)
    tl.store(dx + i, u * r)
    tl.store(term + i, u * a)


def norm_branch(original, hits):
    def backward(ctx, grad):
        x, inv, weight = ctx.saved_tensors
        if (x.dtype != torch.bfloat16 or x.size(-1) != 2048 or inv.numel()*2048 != x.numel()
                or weight.numel() != 2048 or not all(t.is_contiguous() for t in (x, inv, weight, grad))):
            return original(ctx, grad)
        hits["norm_fork"] += 1
        dx = torch.empty_like(x)
        term = torch.empty_like(x, dtype=torch.float32)
        _fork[(x.numel() // 1024,)](x, grad, weight, inv, dx, term, 2048, 1024, enable_fp_fusion=False)
        # Keep ATen's full-width FP32 reduction and the original rsqrt path.
        return dx, term.sum(-1, keepdim=True), None
    return backward


@lru_cache(None)
def _kernel(width, scaled=False):
    # For 2042 float columns torch 2.11 uses a persistent warp, 64 values per lane.
    # Keep the serial additions and descending XOR exchanges. Emit both consumers.
    source = r"""
    #if MERGE_MASK
    extern "C" __global__ void two_views(const unsigned short* x, const float* mask, float* save, unsigned short* use, int rows) {
    #else
    extern "C" __global__ void two_views(const float* x, float* save, unsigned short* use, int rows) {
    #endif
        const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const int lane = threadIdx.x & 31;
        const int base = row * 2042 + lane;
        #if MERGE_MASK
        const int mask_base = ((row/(2042*8))*2042 + row%2042)*2042 + lane;
        #endif
        float a[64];
        float high = __int_as_float(0xff800000);
        #pragma unroll
        for (int j=0; j<64; ++j) {
            #if MERGE_MASK
            a[j] = __int_as_float(0xff800000);
            if (j*32+lane<2042) {
                const float s = __uint_as_float(((unsigned)x[base+32*j])<<16);
                unsigned short u;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(u) : "f"(__fmul_rn(s,0.0625f)));
                a[j] = __fadd_rn(__uint_as_float(((unsigned)u)<<16), mask[mask_base+32*j]);
            }
            #else
            a[j] = (j*32+lane<2042) ? x[base+j*32] : __int_as_float(0xff800000);
            #endif
            high = fmaxf(high,a[j]);
        }
        #pragma unroll
        for (int d=16; d; d>>=1)
            high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,d));
        float s=0.f;
        #pragma unroll
        for (int j=0; j<64; ++j) {
            a[j]=expf(a[j]-high);
            s=__fadd_rn(s,a[j]);
        }
        #pragma unroll
        for (int d=16; d; d>>=1)
            s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,d));
        #pragma unroll
        for (int j=0; j<64; ++j) {
            if (j*32+lane<2042) {
                float y=__fdiv_rn(a[j],s);
                save[base+32*j]=y;
                unsigned short rounded;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(y));
                use[base+32*j]=rounded;
            }
        }
    }
    """
    source = source.replace("MERGE_MASK",str(int(scaled)))
    return torch.cuda._compile_kernel(source.replace("2042",str(width)), "two_views")


def both(x):
    assert x.is_contiguous() and x.dtype == torch.float32 and x.size(-1) in (1530,2042) and x.numel() < 2**31
    p = torch.empty_like(x)
    y = torch.empty_like(x, dtype=torch.bfloat16)
    rows = x.numel() // x.size(-1)
    _kernel(x.size(-1))(grid=((rows+3)//4,1,1), block=(128,1,1), args=[x,p,y,rows])
    return p,y


@lru_cache(None)
def verify(width=2042):
    assert torch.__version__.split("+")[0] == "2.11.0"
    seed = torch.Generator(device="cuda").manual_seed(1212)
    x = torch.randn((4, 257, width), device="cuda", generator=seed)
    x[1, :, width-306:] = torch.finfo(x.dtype).min
    x[2].fill_(torch.finfo(x.dtype).min)
    x[3].mul_(25.0)
    a,b = both(x)
    ref = x.softmax(-1)
    return (int((a != ref).sum().item()), int((b != ref.bfloat16()).sum().item()))


def probability(hits):
    def forward(ctx,scores):
        x = scores.float()
        p,y = both(x)
        ctx.save_for_backward(p)
        ctx.input_dtype = scores.dtype
        hits["two_views"] += 1
        return y
    return forward
