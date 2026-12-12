"""Opt-in FP32 reduction order for 2,554 contiguous columns, torch 2.11 CUDA.

Derivation and version check: aten/src/ATen/native/cuda/SoftMax.cu in PyTorch v2.11.0.
This specialization takes BF16 upstream gradients directly and keeps g*p in registers.
"""
from functools import lru_cache
import torch


@lru_cache(None)
def kernel(fma):
    source = r"""
    extern "C" __global__ void ordered(const unsigned short* g, const float* p, float* dest) {
        const int row = blockIdx.x;
        const int base = row * 2554;
        const int lane = threadIdx.x;
        // Alternating 16-byte alignment. Each lane accumulates its leading
        // scalar (if present), float4 and remaining strided elements in order.
        int pos[5];
        // An even row starts with a full float4 group per thread, then its tail.
        // The 2-float misalignment on odd rows leaves only strided scalar reads.
        if (row & 1) {
            #pragma unroll
            for (int j=0; j<5; ++j) pos[j] = lane-2+512*j;
        } else {
            #pragma unroll
            for (int j=0; j<4; ++j) pos[j] = 4*lane+j;
            pos[4] = 2048+lane;
        }
        float prob[5], product[5];
        float local = 0.0f;
        #pragma unroll
        for (int j=0; j<5; ++j) {
            int col = pos[j];
            prob[j] = product[j] = 0.0f;
            if ((unsigned)col < 2554u) {
                int i = base+col;
                prob[j] = p[i];
                float grad = __uint_as_float(((unsigned)g[i]) << 16);
                product[j] = __fmul_rn(grad,prob[j]);
                local = __fadd_rn(local, product[j]);
            }
        }
        __shared__ float part[512], groups[16], total;
        part[lane] = local;
        __syncthreads();
        if (lane < 16) {
            float a = 0.0f;
            #pragma unroll
            for (int j=0; j<32; ++j) a=__fadd_rn(a, part[32*lane+j]);
            groups[lane]=a;
        }
        __syncthreads();
        if (!lane) {
            float a = 0.0f;
            #pragma unroll
            for (int j=0; j<16; ++j) a=__fadd_rn(a, groups[j]);
            total=a;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0; j<5; ++j) {
            if ((unsigned)pos[j] < 2554u)
                dest[base+pos[j]] = EPILOGUE;
        }
    }
    """
    end = "__fmaf_rn(-prob[j],total,product[j])" if fma else "__fsub_rn(product[j],__fmul_rn(prob[j],total))"
    return torch.cuda._compile_kernel(source.replace("EPILOGUE", end), "ordered")


def grad_row(g, p, fma):
    assert p.size(-1) == 2554 and p.is_contiguous() and p.dtype == torch.float32 and p.data_ptr()%16 == 0
    assert p.shape == g.shape and g.dtype == torch.bfloat16
    out = torch.empty_like(p)
    g = g.contiguous()
    kernel(fma)(grid=(p.numel()//2554, 1, 1), block=(512,1,1), args=[g,p,out])
    return out


@lru_cache(None)
def qualify():
    assert torch.__version__.split("+")[0] == "2.11.0"
    generator = torch.Generator(device="cuda").manual_seed(1121)
    x = torch.randn((3, 256, 2554), device="cuda", generator=generator)
    x[1, :, 1736:] = torch.finfo(x.dtype).min
    x[2] = torch.finfo(x.dtype).min
    g = torch.randn(x.shape, device=x.device, generator=generator, dtype=torch.bfloat16)
    p = x.softmax(-1)
    ref = torch.ops.aten._softmax_backward_data.default(g.float(), p, -1, torch.float32)
    for fma in (True, False):
        if torch.equal(grad_row(g, p, fma), ref):
            return fma
    raise ArithmeticError("No exact match on dense, masked and padded rows")


def backward_for(fma, hits):
    def backward(ctx, grad):
        p, = ctx.saved_tensors
        hits["ordered"] += 1
        return grad_row(grad, p, fma).to(ctx.input_dtype)
    return backward


@lru_cache(None)
def _kernel():
    # Unlike 2042, 2554 uses the block reduction in ATen, not the persistent warp path.
    source = r"""
    __device__ float warp_max(float a) {
        #pragma unroll
        for (int d=16; d; d>>=1) a=fmaxf(a,__shfl_down_sync(0xffffffff,a,d));
        return a;
    }
    __device__ float warp_sum(float a) {
        #pragma unroll
        for (int d=16; d; d>>=1) a=__fadd_rn(a,__shfl_down_sync(0xffffffff,a,d));
        return a;
    }
    extern "C" __global__ void two_views(const float* x, float* save, unsigned short* use, int rows) {
        const int lane = threadIdx.x;
        const int base = blockIdx.x*2554+lane;
        __shared__ float part[32], total;
        const float low=__int_as_float(0xff800000);
        float a[3], high=low;
        #pragma unroll
        for (int j=0; j<3; ++j) {
            a[j] = (lane+j*1024<2554) ? x[base+j*1024] : low;
            high=fmaxf(high,a[j]);
        }
        high=warp_max(high);
        if ((lane&31)==0) part[lane>>5]=high;
        __syncthreads();
        if (lane<32) {
            high=warp_max(part[lane]);
            if (lane==0) total=high;
        }
        __syncthreads();
        high=total;
        float sum=0.f;
        #pragma unroll
        for (int j=0; j<3; ++j) {
            a[j]=expf(a[j]-high);
            sum=__fadd_rn(sum,a[j]);
        }
        sum=warp_sum(sum);
        if ((lane&31)==0) part[lane>>5]=sum;
        __syncthreads();
        if (lane<32) {
            sum=warp_sum(part[lane]);
            if (lane==0) total=sum;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0; j<3; ++j) {
            if (lane+j*1024<2554) {
                float y=__fdiv_rn(a[j],total);
                save[base+1024*j]=y;
                unsigned short rounded;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(y));
                use[base+1024*j]=rounded;
            }
        }
    }
    """
    return torch.cuda._compile_kernel(source, "two_views")


def both(x):
    assert x.is_contiguous() and x.dtype == torch.float32 and x.size(-1) == 2554 and x.numel() < 2**31
    p = torch.empty_like(x)
    y = torch.empty_like(x, dtype=torch.bfloat16)
    rows = x.numel() // 2554
    _kernel()(grid=(rows,1,1), block=(1024,1,1), args=[x,p,y,rows])
    return p,y


@lru_cache(None)
def verify():
    assert torch.__version__.split("+")[0] == "2.11.0"
    seed = torch.Generator(device="cuda").manual_seed(1212)
    x = torch.randn((4, 257, 2554), device="cuda", generator=seed)
    x[1, :, 1736:] = torch.finfo(x.dtype).min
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
