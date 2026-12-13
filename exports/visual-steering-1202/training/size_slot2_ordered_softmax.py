"""Opt-in FP32 reduction order for 2,042 contiguous columns, torch 2.11 CUDA.

Derivation and version check: aten/src/ATen/native/cuda/SoftMax.cu in PyTorch v2.11.0.
This specialization takes BF16 upstream gradients directly and keeps g*p in registers.
"""
from functools import lru_cache
import torch


@lru_cache(None)
def kernel(fma,width,scaled=False):
    source = r"""
    extern "C" __global__ void ordered(const unsigned short* g, const float* p, OUTPUT_TYPE* dest) {
        const int row = blockIdx.x;
        const int base = row * 2042;
        const int lane = threadIdx.x;
        // Alternating 16-byte alignment. Each lane accumulates its leading
        // scalar (if present), float4 and remaining strided elements in order.
        const int v = (row & 1) ? 254 : 0;
        int pos[8];
        #pragma unroll
        for (int j=0; j<4; ++j) pos[j] = v + 4*lane + j;
        #pragma unroll
        for (int j=0; j<4; ++j) pos[j+4] = v+1024+lane+256*j;
        if (v) {
            #pragma unroll
            for (int j=7; j>0; --j) pos[j] = pos[j-1];
            pos[0] = lane-2;
        }
        float prob[8], product[8];
        float local = 0.0f;
        #pragma unroll
        for (int j=0; j<8; ++j) {
            int col = pos[j];
            prob[j] = product[j] = 0.0f;
            if ((unsigned)col < 2042u) {
                int i = base+col;
                prob[j] = p[i];
                float grad = __uint_as_float(((unsigned)g[i]) << 16);
                product[j] = __fmul_rn(grad,prob[j]);
                local = __fadd_rn(local, product[j]);
            }
        }
        __shared__ float part[256], groups[8], total;
        part[lane] = local;
        __syncthreads();
        if (lane < 8) {
            float a = 0.0f;
            #pragma unroll
            for (int j=0; j<32; ++j) a=__fadd_rn(a, part[32*lane+j]);
            groups[lane]=a;
        }
        __syncthreads();
        if (!lane) {
            float a = 0.0f;
            #pragma unroll
            for (int j=0; j<8; ++j) a=__fadd_rn(a, groups[j]);
            total=a;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0; j<8; ++j) {
            if ((unsigned)pos[j] < 2042u) {
                const float result = EPILOGUE;
                #if MERGE_SCALE
                unsigned short rounded, scaled;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(result));
                float s = __uint_as_float(((unsigned)rounded)<<16);
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(scaled) : "f"(__fmul_rn(s,0.0625f)));
                dest[base+pos[j]] = scaled;
                #else
                dest[base+pos[j]] = result;
                #endif
            }
        }
    }
    """
    source = source.replace("OUTPUT_TYPE", "unsigned short" if scaled else "float")
    source = source.replace("MERGE_SCALE",str(int(scaled)))
    end = "__fmaf_rn(-prob[j],total,product[j])" if fma else "__fsub_rn(product[j],__fmul_rn(prob[j],total))"
    return torch.cuda._compile_kernel(source.replace("2042",str(width)).replace("EPILOGUE", end), "ordered")


def grad_row(g, p, fma, scaled=False):
    assert p.size(-1) in (1530,2042) and p.is_contiguous() and p.dtype == torch.float32 and p.data_ptr()%16 == 0
    assert p.shape == g.shape and g.dtype == torch.bfloat16
    out = torch.empty_like(p,dtype=torch.bfloat16 if scaled else torch.float32)
    g = g.contiguous()
    kernel(fma,p.size(-1),scaled)(grid=(p.numel()//p.size(-1), 1, 1), block=(256,1,1), args=[g,p,out])
    return out


@lru_cache(None)
def qualify(width=2042):
    assert torch.__version__.split("+")[0] == "2.11.0"
    generator = torch.Generator(device="cuda").manual_seed(1121)
    x = torch.randn((3, 256, width), device="cuda", generator=generator)
    x[1, :, width-306:] = torch.finfo(x.dtype).min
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
