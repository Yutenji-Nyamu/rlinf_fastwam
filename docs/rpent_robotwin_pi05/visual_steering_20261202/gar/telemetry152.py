"""Validate only observation counters in a temporary copy while model trials keep their original code."""
from pathlib import Path
import sys,os,json,time,subprocess,tempfile
root=Path(__file__).resolve().parent
import style_build152 as build
assert sys.argv[1]=='check'
from gar_priority117 import PY
main=build.D
with tempfile.TemporaryDirectory(dir=root.parent,prefix='counts152-')as name:
    temp=Path(name)
    build.D=temp
    build.stage()
    for f in temp.glob('*'):
        if f.is_file()and (main/f.name).read_bytes()!=f.read_bytes():
            assert f.name in ('style_data152.py','train142_worker.py'),f.name
    current=json.loads((root/'sample152.json').read_bytes())
    sample=(root/'sample152.py').read_text().replace("D=G/'train152'",'D=Path('+repr(name)+')')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='')
    init='__file__='+repr(str(root/'sample152.py'))+'\n'
    subprocess.run([PY,'-Bu','-c',init+sample,'test'],check=True,cwd=build.G.parents[2],env=env)
    assert current==json.loads((root/'sample152.json').read_bytes())
    for key in ['style_data152.py','train142_worker.py']:
        if (temp/key).read_bytes()!=(main/key).read_bytes():
            os.replace(temp/key,main/key)
    print('Counts verified; training math and sampler unchanged',flush=True)
