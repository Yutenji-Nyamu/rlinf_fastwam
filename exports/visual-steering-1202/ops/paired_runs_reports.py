"""Publish the small catalogue first. Large run archives are transferred separately."""
from paired_runs_archive import *
from paired_runs_experts import files
def run():
    head=STAGE/'model-index'
    head.mkdir(exist_ok=True,parents=True)
    for name in ['README.md','evaluation-map.json','inference-only.json','checkpoints.json']:
        shutil.copyfile(STAGE/'prompts'/name,head/name)
    table={j:sorted(files(j))for j in ['action-expert-raw','raw']}
    put(head/'expert-steps.json',table)
    # The same README will be present after the main transfer.
    d=STAGE/'eval-index'
    d.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(STAGE/'drawer-evals/README.md',d/'README.md')
    shutil.copytree(STAGE/'catalogue',d/'experiments/catalogue',dirs_exist_ok=True)
    record={}
    for parent in ('expert-finals','expert-5k'):
        for p in (STAGE/parent).glob('experts/*/*/patch.json'):
            data=read(p)
            record[p.parent.name]={k:v for k,v in data.items()if k!='parts'}
    put(head/'evaluated-experts.json',record)
    # These files have their final content and are disjoint from the active large LFS requests.
    import paired_runs_archive as common
    common._upload('eval-index','dataset',4)
    common._upload('model-index','model',4)
    bundle=STAGE/'reports53.zip'
    assert digest(bundle)=='d1c63af96abcbf8b18366872e426505d64addafe767e95928810db700dcc39db'
    with zipfile.ZipFile(bundle)as z:
        assert len(z.namelist())==39 and not z.testzip()
        for p in z.namelist():assert Path(p).name==p and Path(p).suffix in ('.png','.html','.zip','.gz','.json')
    dest=STAGE/'reports'/'reports'
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(bundle,dest/'reports-261214.zip')
    put(dest/'files.json',[dict(path=p.filename,bytes=p.file_size)for p in z.infolist()])
    shutil.copytree(STAGE/'evidence-release/experiments',STAGE/'reports'/'experiments',dirs_exist_ok=True)
    common._upload('reports','dataset',6)
if __name__=='__main__':run()
