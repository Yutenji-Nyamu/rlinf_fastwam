"""Verify the key mapping, mixed dtypes, shapes and all tensor bytes without loading either model."""
import argparse
import json
from pathlib import Path
import struct

def header(handle):
    size, = struct.unpack("<Q",handle.read(8))
    metadata=json.loads(handle.read(size))
    metadata.pop("__metadata__",None)
    return metadata, 8 + size

def compare(original,native):
    with original.open("rb") as src,native.open("rb") as dst:
        source,src_start=header(src)
        target,dst_start=header(dst)
        if not all(k.startswith("model.") for k in source) or {k.removeprefix("model.") for k in source}!=set(target):
            raise ValueError("Tensor name mapping differs")
        total=0
        for name,a in source.items():
            b=target[name.removeprefix("model.")]
            if (a["dtype"],a["shape"])!=(b["dtype"],b["shape"]):
                raise ValueError(f"Contract differs for {name}")
            s0,s1=a["data_offsets"];d0,d1=b["data_offsets"]
            if s1-s0!=d1-d0:raise ValueError(f"Byte count differs for {name}")
            src.seek(src_start+s0);dst.seek(dst_start+d0)
            remaining=s1-s0
            while remaining:
                n=min(remaining,8<<20)
                left,right=src.read(n),dst.read(n)
                if len(left)!=n or left!=right:raise ValueError(f"Tensor data differs for {name}")
                remaining-=n
            total+=s1-s0
    return dict(tensors=len(source),tensor_bytes=total,all_values_dtypes_shapes_equal=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("native",type=Path)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    out=json.dumps(compare(a.original,a.native),indent=2)
    print(out)
    if a.report:a.report.write_text(out+"\n")
