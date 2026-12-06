"""Map the installed task experts and their native action families, including task-local helpers."""
import ast
from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
import sys


BASE=Path(__file__).resolve().parents[1]


def method_bodies(path):
    tree=ast.parse(path.read_bytes())
    task=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name==path.stem)
    return {m.name:m for m in task.body if isinstance(m,ast.FunctionDef)}


def inspect(path):
    methods=method_bodies(path)
    visit=['play_once']
    used=set()
    calls=Counter()
    while visit:
        name=visit.pop()
        if name in used:continue
        used.add(name)
        for expr in ast.walk(methods[name]):
            if not isinstance(expr,ast.Call) or not isinstance(expr.func,ast.Attribute):continue
            f=expr.func
            if isinstance(f.value,ast.Name) and f.value.id=='self':
                calls[f.attr]+=1
                if f.attr in methods and f.attr not in used:visit.append(f.attr)
    return dict(task=path.stem,entry=methods['play_once'].lineno,native_success='check_success' in methods,
                local_methods=sorted(used),self_calls=dict(sorted(calls.items())))


if __name__=='__main__':
    plan=json.loads((BASE/'collection-queue.json').read_bytes())
    folder=Path(plan['source_cache'])/'envs'
    tasks=sorted({item['task'] for item in plan['episodes']})
    installed=Path(find_spec('robotwin').origin).parent/'envs'
    results=[inspect(installed/f'{task}.py') for task in tasks]
    cache_differences={}
    for row in results:
        name=row['task']+'.py'
        native,cached=method_bodies(installed/name),method_bodies(folder/name)
        names=set(row['local_methods'])|{'check_success','load_actors'}
        changed=sorted(k for k in names if k not in cached or k not in native or ast.dump(cached[k])!=ast.dump(native[k]))
        if changed:cache_differences[row['task']]=changed
    sys.path.insert(0,str(BASE/'inference'))
    from expert_stages import SINGLE_OBJECT_PLACEMENT
    summary=Counter(name for row in results for name in row['self_calls'])
    out=dict(task_count=len(tasks),play_once=len(results),native_success=sum(row['native_success'] for row in results),
             tasks_using_method=dict(summary.most_common()),held_object_task_sources=sorted(SINGLE_OBJECT_PLACEMENT),
             cache_differences_in_expert_scene_or_success=cache_differences,tasks=results)
    (BASE/'results/official-task-recovery-map-1206.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!='tasks'}))
