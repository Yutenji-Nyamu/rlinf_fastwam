"""python restore159.py <download-directory> <empty-output-directory>"""
import hashlib,json,sys,zipfile,shutil
from pathlib import Path
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
    return h.hexdigest()
def main(src,dst):
    index=json.loads((src/'volumes.json').read_bytes())
    assert index['index']==sha(src/'manifest159.json')
    dst.mkdir(parents=True,exist_ok=False)
    bank=dst/'dense158';bank.mkdir()
    count=0
    for f,v in index['volumes'].items():
        assert Path(f).name==f and sha(src/f)==v['sha256']
        with zipfile.ZipFile(src/f)as z:
            for episode in v['episodes']:
                assert episode not in ('','.','..')and Path(episode).name==episode
                folder=bank/episode;folder.mkdir()
                for name in ('pass.json','episode.json','q.npy','rgb.npy','execution.npz'):
                    with z.open(f'episodes/{episode}/{name}')as rd,(folder/name).open('xb')as wr:
                        shutil.copyfileobj(rd,wr,1<<20)
                receipt=json.loads((folder/'pass.json').read_bytes())
                for name in ('q.npy','rgb.npy','execution.npz'):assert sha(folder/name)==receipt['sha'][name]
                count+=1
    assert count==index['episodes']
    shutil.copyfile(src/'manifest159.json',bank/'manifest159.json')
    print(count,'episodes restored')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
