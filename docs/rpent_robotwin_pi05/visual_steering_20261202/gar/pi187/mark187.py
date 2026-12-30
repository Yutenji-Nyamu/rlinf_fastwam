from pathlib import Path
import os,json,time
here=Path(__file__).resolve().parent
home=Path.home()
def mark():
    known={home/'gar183/restore187-test':'187-audit',
           Path('/data2')/home.name/'gar186-restorecheck':'186-audit',
           here.parent/'ms187/repro186':'bundle-build',
           here.parent/'ms187/early-partial-panel.zip':'intermediate'}
    out={}
    for path,name in known.items():
        if not path.exists():continue
        assert path.resolve()==path and path.stat().st_uid==os.getuid()
        seen=set();b=0;n=0;shared=0;skipped=0
        for f in ([path]if path.is_file()else path.rglob('*')):
            if f.is_symlink():skipped+=1;continue
            if not f.is_file():continue
            stat=f.stat()
            if stat.st_nlink!=1 or stat.st_uid!=os.getuid():shared+=1;continue
            b+=stat.st_blocks*512
            seen.add((stat.st_dev,stat.st_ino));n+=1
        entry=dict(path=str(path),files=n,GiB=round(b/2**30,3),external_or_linked=skipped+shared,open_files=0)
        for p in Path('/proc').glob('[0-9]*'):
            try:
                if p.stat().st_uid!=os.getuid():continue
                for fd in (p/'fd').iterdir():
                    try:st=fd.stat()
                    except OSError:continue
                    if (st.st_dev,st.st_ino)in seen:entry['open_files']+=1
            except OSError:continue
        out[name]=entry
    return dict(items=out,automatic=False,delete=False,at=time.strftime('%F %T'),requires='verify archive and recheck users before release')
if __name__=='__main__':
    obj=mark()
    (here/'cleanup-candidates187.json').write_text(json.dumps(obj,indent=1))
    print(obj)
