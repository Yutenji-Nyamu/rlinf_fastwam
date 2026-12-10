"""Restore the original full_weights.pt from lossless transport shards."""
import argparse
import hashlib
import json
import os
import zlib
from pathlib import Path
import numpy as np

def restore(folder):
    manifest=json.loads((folder/'parts.json').read_bytes())
    output=folder/manifest['weight']
    def checksum(p):
        h=hashlib.sha256()
        with p.open('rb') as inp:
            for b in iter(lambda:inp.read(8<<20),b''):h.update(b)
        return h.hexdigest()
    if output.is_file():
        if checksum(output)==manifest['sha256']:return output
        raise ValueError(f'Existing file has a different digest: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+'.partial-'+str(os.getpid()));digest=hashlib.sha256()
    try:
        with tmp.open('xb') as fp:
            for part in manifest['parts']:
                packed=(folder/part['path']).read_bytes()
                if hashlib.sha256(packed).hexdigest()!=part['sha256']:raise ValueError(part['path'])
                s=zlib.decompress(packed);n=len(s)//4*4
                raw=np.frombuffer(s[:n],np.uint8).reshape(4,-1).T.copy().tobytes()+s[n:]
                fp.write(raw);digest.update(raw)
        if digest.hexdigest()!=manifest['sha256'] or tmp.stat().st_size!=manifest['bytes']:raise ValueError('Restored file differs')
        os.replace(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    return output
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    print(restore(parser.parse_args().folder))
