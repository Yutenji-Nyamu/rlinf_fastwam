"""Resolve the official stamp placement setting to a Git commit for comparison."""
import ast
import base64
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def fetch(url):
    request=Request(url,headers={'Accept':'application/vnd.github+json','User-Agent':'RoboTwin-expert-comparison'})
    with urlopen(request,timeout=18) as response:
        return json.load(response)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-dir',type=Path,help='Compare local task source files with the same official revision')
    args=parser.parse_args()
    repo='RoboTwin-Platform/RoboTwin'
    api='https://api.github.com/repos/'+repo
    commit=fetch(api+'/commits/main')['sha']
    file=fetch(f'{api}/contents/envs/stamp_seal.py?ref={commit}')
    code=base64.b64decode(file['content']).decode()
    (place,)= [n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='place_actor']
    pre_dis=ast.literal_eval(next(arg.value for arg in place.keywords if arg.arg=='pre_dis'))
    result={'repository':repo,'commit':commit,'blob':file['sha'],'placement_pre_dis_m':pre_dis,
            'source':f'https://github.com/{repo}/blob/{commit}/envs/stamp_seal.py#L{place.lineno}'}
    print(json.dumps(result))
    path=Path(__file__).resolve().parents[1]/'public/upstream-stamp-recipe-1206.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    if args.task_dir:
        names={f['name']:f['sha'] for f in fetch(f'{api}/contents/envs?ref={commit}')}
        def compare(local):
            data=local.read_bytes().replace(b'\r\n',b'\n')
            blob=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            if blob==names[local.name]:return {'task':local.stem,'identical_file':True}
            remote=base64.b64decode(fetch(f'{api}/git/blobs/{names[local.name]}')['content'])
            def methods(src):
                cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name==local.stem)
                return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef)}
            source,latest=methods(data),methods(remote)
            changed=sorted(k for k in source.keys()|latest.keys() if source.get(k)!=latest.get(k))
            return dict(task=local.stem,identical_file=False,changed_methods=changed,installed_blob=blob,upstream_blob=names[local.name])
        locals_=sorted(args.task_dir.glob('*.py'))
        with ThreadPoolExecutor(max_workers=4) as pool:comparison=list(pool.map(compare,locals_))
        differences={r['task']:r['changed_methods'] for r in comparison if r.get('changed_methods')}
        audit=dict(commit=commit,tasks=len(comparison),files_identical=sum(r['identical_file'] for r in comparison),
                   changed_task_methods=differences,comparison=comparison)
        path.with_name('upstream-official-task-comparison-1206.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
        print(json.dumps({k:v for k,v in audit.items() if k!='comparison'}))
