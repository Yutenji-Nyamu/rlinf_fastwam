"""Compare the scoped source payload and RPent runtime files with all three remote Git heads."""
import argparse
import collections
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args]).decode().strip()


def tree(root):
    return {r.split('\t',1)[1]:r.split('\t',1)[0].split()[2] for r in git(root,'ls-tree','-r','HEAD').splitlines()}


def blob(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()


def remote(root):
    branch=git(root,'branch','--show-current');head=git(root,'rev-parse','HEAD')
    assert git(root,'ls-remote','publication','refs/heads/'+branch).split()[0]==head
    return dict(branch=branch,commit=head)


def main():
    p=argparse.ArgumentParser();p.add_argument('payload',type=Path);a=p.parse_args()
    root=B/'rlinf';head=remote(root);tracked=tree(root);groups=collections.Counter();missing=[]
    with tarfile.open(a.payload) as tar:
        for item in tar:
            data=tar.extractfile(item).read();name=item.name
            if name.endswith(('.py','.sh','.md','.txt','.json','.yaml')):data=data.rstrip(b'\r\n')+b'\n'
            if tracked.get(name)!=blob(data):missing.append(name)
            parts=Path(name).parts
            groups[('docs' if parts[0]=='docs' else parts[2] if len(parts)>3 else 'root')]+=1
    native=json.loads((B/'results/published-sft.json').read_bytes())['native_files']
    for f in native:
        if tracked.get(f)!=blob((root/f).read_bytes()):missing.append(f)
    native_repos=[]
    for prior in json.loads((B/'results/published-rpent.json').read_bytes()):
        r=B/('rpent-latest' if 'latest' in prior['branch'] else 'rpent'); h=remote(r); tr=tree(r)
        assert h['commit']==prior['commit']
        for f in set(prior['files']):
            if tr.get(f)!=blob((r/f).read_bytes()):missing.append(h['branch']+'/'+f)
        native_repos.append(dict(**h,verified_files=len(set(prior['files']))))
    report=dict(**head,files=sum(groups.values()),categories=dict(groups),native_rlinf=len(native),rpent=native_repos,missing=missing)
    print(json.dumps(report));assert not missing
    (B/'results/instruction-source-audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
