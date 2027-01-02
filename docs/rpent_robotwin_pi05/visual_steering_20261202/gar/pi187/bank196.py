"""CPU-only: two simultaneous writers with non-overlapping 16-row batches."""
import fcntl
import hashlib
import json
import mmap
import os
import statistics
import time

B = 16
ROW = 18 * 2 * 968 * 256 * 2
SIZE = ROW * B * 2
REC = 33


def run(mode):
    data = os.memfd_create("probe-data")
    index = os.memfd_create("probe-index")
    split = mode == 'row_pair'
    outputs = [data, os.memfd_create("second-half")] if split else [data]
    for f in outputs:
        os.ftruncate(f, SIZE//len(outputs))
    os.ftruncate(index, REC * 2 * B)
    ready, signal = os.pipe()
    start, go = os.pipe()
    read, send = os.pipe()
    children = []
    for rank in range(2):
        pid = os.fork()
        if pid:
            children.append(pid)
            continue
        # Separate file descriptions so a whole-file lock really serializes.
        fd = os.open('/proc/self/fd/' + str(index), os.O_RDWR)
        target = outputs[rank] if split else data
        dst = mmap.mmap(target, SIZE//len(outputs))
        src = [bytes([i+1]) * ROW for i in range(rank*B, rank*B+B)]
        os.write(signal, b'1')
        os.read(start, 1)
        t0 = time.perf_counter()
        wait = 0.
        for j, row in enumerate(src):
            slot = rank*B + j
            offset = (j if split else slot) * ROW
            t = time.perf_counter()
            def lock(op):
                if mode.startswith('row'):
                    fcntl.lockf(fd, op, REC, slot * REC)
                else:
                    fcntl.flock(fd, op)
            lock(fcntl.LOCK_EX)
            wait += time.perf_counter() - t
            assert os.pread(fd, 1, slot * REC) == b'\0'
            if mode.endswith('mapped'):
                dst[offset:offset + ROW] = row
            else:
                assert os.pwrite(target, row, offset) == ROW
            assert os.pwrite(fd, bytes([slot+1])*32, slot*REC+1) == 32
            assert os.pwrite(fd, b'\1', slot*REC) == 1
            lock(fcntl.LOCK_UN)
        os.write(send, ('%.8f %.8f\n' % (time.perf_counter()-t0, wait)).encode())
        os._exit(0)
    for i in children:
        assert os.read(ready,1) == b'1'
    os.write(go,b'11')
    for pid in children:
        assert os.waitpid(pid,0)[1] == 0
    os.close(send)
    times = [tuple(map(float,row.split())) for row in os.read(read,512).splitlines()]
    assert len(times) == 2
    check = hashlib.sha256()
    for f in outputs:
        with mmap.mmap(f, SIZE//len(outputs), access=mmap.ACCESS_READ) as m:
            check.update(m)
        os.close(f)
    key = check.hexdigest()
    assert os.pread(index, REC*2*B, 0) == b''.join(b'\1'+bytes([i+1])*32 for i in range(2*B))
    for f in (index,ready,signal,start,go,read):
        os.close(f)
    return key, [round(1000*max(t[0] for t in times),2), round(1000*sum(t[1] for t in times),2)]


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('validation required')
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    modes = ['whole_write','row_write','whole_mapped','row_mapped','row_pair']
    reference = None
    results = {k: [] for k in modes}
    for k in modes + modes[::-1] + modes[1:] + modes[:1] + modes[:1] + modes[:0:-1]:
        key, r = run(k)
        reference = reference or key
        assert key == reference
        results[k].append(r)
    print(json.dumps(dict(rows=2*B, bytes_per_row=ROW, raw_ms=results,
                          medians={k:round(statistics.median(x[0]for x in v),2)for k,v in results.items()})))
