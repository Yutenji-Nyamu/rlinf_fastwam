"""Attribute physical CUDA kernels of existing Kineto rank traces, offline."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def key(event, *names):
    args = event.get('args', {})
    for name in names:
        value = args.get(name)
        if value is not None and str(value) != '-1':
            return str(value)
    return None


def family(name, ops):
    name = name.lower()
    names = [op.lower() for op in ops]
    both = ' '.join([name, *names])
    if 'nccl' in name:
        return 'NCCL'
    if any(s in both for s in ('flash_attention', 'scaled_dot_product_flash', 'fmha', 'efficient_attention')):
        return 'fused_attention'
    if 'softmax' in both:
        return 'softmax'
    if any(op in ('aten::bmm', 'aten::baddbmm') or 'bmmbackward' in op for op in names):
        return 'batched_matrix_product'
    if any(s in name for s in ('gemm', 'nvjet', 'cutlass', 'matmul', 'cublas')) or any(
            op in ('aten::mm', 'aten::addmm', 'aten::linear', 'aten::matmul') for op in names):
        return 'other_matrix_product'
    if any(s in both for s in ('layer_norm', 'rms_norm', 'layernorm', 'rmsnorm')):
        return 'named_norm'
    if any(s in both for s in ('gelu', 'silu')):
        return 'activation'
    if any(s in name for s in ('copy', 'memcpy', 'memset')):
        return 'copy_or_memset'
    return 'remaining'


def read_trace(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        events = json.load(stream)['traceEvents']
    by_thread, cpu_by_id, runtime_by_corr = defaultdict(list), {}, {}
    parents = {}
    device = []
    for e in events:
        if e.get('ph') != 'X' or 'dur' not in e:
            continue
        cat = e.get('cat', '')
        if cat in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            device.append(e)
        if cat not in ('cpu_op', 'user_annotation', 'cuda_runtime', 'cuda_driver'):
            continue
        by_thread[(e.get('pid'), e.get('tid'))].append(e)
        ext = key(e, 'External id', 'External Id')
        corr = key(e, 'correlation')
        if ext is not None and cat == 'cpu_op':
            cpu_by_id[ext] = e
        if corr is not None and cat in ('cuda_runtime', 'cuda_driver'):
            runtime_by_corr[corr] = e
    for items in by_thread.values():
        stack = []
        for e in sorted(items, key=lambda v: (v['ts'], -v['dur'])):
            end = e['ts'] + e['dur']
            while stack and (stack[-1]['ts'] + stack[-1]['dur'] < end or
                             stack[-1]['ts'] + stack[-1]['dur'] <= e['ts']):
                stack.pop()
            if stack:
                parents[id(e)] = stack[-1]
            stack.append(e)
    groups, inner_ops, matrix_shapes, modules = Counter(), Counter(), Counter(), Counter()
    tagged_ms = backward_scope_ms = 0.0
    for e in device:
        ms = e['dur'] / 1000
        runtime = runtime_by_corr.get(key(e, 'correlation'))
        op = cpu_by_id.get(key(e, 'External id', 'External Id'))
        if op is None and runtime:
            op = cpu_by_id.get(key(runtime, 'External id', 'External Id'))
        current = op or runtime
        stack = []
        while current:
            stack.append(current)
            current = parents.get(id(current))
        ops = [v['name'] for v in stack if v.get('cat') == 'cpu_op']
        group = family(e['name'], ops)
        groups[group] += ms
        if ops:
            tagged_ms += ms
            inner_ops[ops[0]] += ms
        if any('backward' in s.lower() for s in ops):
            backward_scope_ms += ms
        if group in ('other_matrix_product', 'batched_matrix_product'):
            for v in stack:
                dimensions = v.get('args', {}).get('Input Dims')
                if v['name'] in ('aten::mm', 'aten::addmm', 'aten::bmm') and dimensions:
                    matrix_shapes[(v['name'], str(dimensions))] += ms
                    break
        for v in stack:
            if 'nn.Module:' in v['name'] or v['name'].startswith('## ParamComms'):
                modules[v['name']] += ms
                break
    def top(counts, n):
        return [[k, round(v, 1)] for k, v in counts.most_common(n)]
    return dict(rank_file=path.name, physical_events=len(device), summed_device_ms=round(sum(groups.values()), 1),
                cpu_op_linked_ms=round(tagged_ms, 1), explicit_backward_scope_ms=round(backward_scope_ms, 1),
                families_ms=top(groups, 12), innermost_ops_ms=top(inner_ops, 12),
                matrix_shapes_ms=top(matrix_shapes, 5), named_modules_ms=top(modules, 5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    root = parser.parse_args().directory
    paths = sorted(p for p in root.glob('trace-rank-*.json*') if p.suffix in ('.gz', '.json'))
    if not paths:
        raise SystemExit(f'No trace-rank-*.json[.gz] directly under {root}')
    for path in paths:
        print(json.dumps(read_trace(path)), flush=True)
