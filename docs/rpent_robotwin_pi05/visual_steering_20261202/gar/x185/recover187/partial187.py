"""Early end-to-end CPU check on the actual completed subset. Writes only stage8."""
from cohort187 import *
import subprocess
stage=H/'pool187/stage8'
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if not (D/'subset8.json').exists():
        all_rows=read(D/'partial.json')['items']
        labels=Path.home()/'gar183/pool187/by_key'
        rows=[r for r in all_rows if (labels/(r['key']+'.safetensors')).is_file() and (D/'checks_issued'/r['key']/'pass.json').is_file()][:8]
        assert len(rows)==8
        save(D/'subset8.json',dict(items=rows,starts=sum(len(r['starts'])for r in rows)))
        save(D/'subset8_checks.json',dict(items=[read(D/'checks_issued'/r['key']/'pass.json')for r in rows]))
    for name in ['merge187.py','pack187.py','reader187.py']:
        body=(R/name).read_text()
        body=body.replace("D/'pool.json'","D/'subset8.json'").replace("else 'pool.json'","else 'subset8.json'").replace("D/'verified_issued.json'","D/'subset8_checks.json'")
        body=body.replace("'pool187/full'","'pool187/stage8'").replace("else 'full'","else 'stage8'").replace("LABELS/'full'","LABELS/'stage8'").replace("gar183/pool187/full","gar183/pool187/stage8")
        body=body.replace("len(extra)==58 and sum(bool(r['prior_eval_ok'])for r in extra)==2","len(extra)==8").replace("len(extra)==58","len(extra)==8").replace("len(records)==58","len(records)==8")
        body=body.replace("meta['episodes']==2981","meta['episodes']==2931").replace("np.arange(E,E+58)","np.arange(E,E+8)").replace("added_episodes=58","added_episodes=8")
        assert 'stage8'in body
        subprocess.run([sys.executable,'-Bu','-','run'],input=body,cwd=R,text=True,check=True)
    print(read(stage/'check187.json'))
if __name__=='__main__':main()
