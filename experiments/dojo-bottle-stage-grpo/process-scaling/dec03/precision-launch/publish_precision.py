"""Publish the small precision patch while preserving unrelated branch features."""
import ast,json,os,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');repo=b/'rlinf'
live=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
branch='codex/dojo-bottle-stage-grpo-20261129'
prefix='experiments/dojo-bottle-stage-grpo/process-scaling/dec03/'
env=dict(os.environ,GIT_INDEX_FILE=str(b/'results/precision-publication-index'))
def git(*args,input=None):
    p=subprocess.run(['git',*args],cwd=repo,env=env,input=input,text=True,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-2200:])
    return p.stdout.strip()
assert git('remote','get-url','publication')=='git@github.com:Yutenji-Nyamu/rlinf_fastwam.git'
git('fetch','publication',branch);head=git('rev-parse','FETCH_HEAD');files={}
with tarfile.open(b/'results/precision-publication.tar.gz') as tf:
    for item in tf:
        assert item.isfile() and '..' not in Path(item.name).parts
        assert item.name in ('README.md','RESEARCH_CAVEATS.md') or item.name.startswith('precision-launch/')
        assert Path(item.name).suffix in ('.md','.py','.json')
        content=tf.extractfile(item).read().decode('utf-8-sig')
        if item.name.endswith('.py'):ast.parse(content)
        files[prefix+item.name]=content

# Apply only the new integration blocks to the branch's existing files.
# Its OpenPI file also contains separate distillation/telemetry work, retained here.
strategy='rlinf/hybrid_engines/fsdp/strategy/fsdp.py'
action='rlinf/models/embodiment/openpi/openpi_action_model.py'
installer=(live/'ops/install_precision.py').read_text()
tree=ast.parse(installer)
blocks=[ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='block' for t in node.targets)]
anchors=[ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='anchor' for t in node.targets)]
assert len(blocks)==len(anchors)==2
for path,anchor,block,token in zip([strategy,action],anchors,blocks,
                                 ['fp32_master_native_policy','_fp32_master_expert_compute_dtype']):
    content=git('show',head+':'+path)+'\n'
    assert block in (live/'source'/path).read_text()
    if token not in content:
        assert content.count(anchor)==1
        content=content.replace(anchor,block+anchor)
    ast.parse(content);files[path]=content
helper='rlinf/hybrid_engines/fsdp/fp32_master_policy.py'
files[helper]=(live/'source'/helper).read_text()
assert files[helper]==files[prefix+'precision-launch/fp32_master_policy.py']
for name in ['first-update-verified.json','cpu-precision.json','config-diff.json','activation-dtype-fix.json']:
    files[prefix+'precision-launch/'+name]=(live/name).read_text()
if (live/'resume-verified.json').exists():
    files[prefix+'precision-launch/resume-verified.json']=(live/'resume-verified.json').read_text()
git('read-tree',head)
for name,content in files.items():
    content='\n'.join(line.rstrip() for line in content.splitlines())+'\n'
    blob=git('hash-object','-w','--stdin',input=content)
    git('update-index','--add','--cacheinfo','100644',blob,name)
git('diff','--cached','--check',head)
assert set(git('diff','--cached','--name-only',head).splitlines())<=set(files)
print(git('diff','--cached','--stat',head),flush=True)
tree=git('write-tree')
commit=git('commit-tree',tree,'-p',head,'-m','fix: preserve FP32 GRPO updates with native mixed precision') if tree!=git('rev-parse',head+'^{tree}') else head
git('push','publication',commit+':refs/heads/'+branch)
assert git('ls-remote','publication','refs/heads/'+branch).split()[0]==commit
result=dict(branch=branch,commit=commit,verified_remote=True,files=list(files))
(live/'published-precision.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
