"""Bypass unmatchable instructions before expert planning. Applies to the local study copy only."""
from pathlib import Path
A=Path(__file__).resolve().parent
def stage():
    src=A.parent/'multi181/screen181.py'
    copy=A/src.name
    assert not copy.is_symlink()and src.resolve()!=copy.resolve()
    raw=src.read_text()
    target='        params=task.play_once()["info"]'
    assert raw.count(target)==1
    script=raw.replace(target,'''        preview=None
        if name in ("place_cans_plasticbox","scan_object"):
            # In these two native tasks get_info() and play_once() derive exactly the same
            # object names and scanner side from the initial state, before the first motion.
            preview=task.get_info()
            state=random.getstate()
            try:available=choose(name,seed,training,preview)
            finally:random.setstate(state)
            if available is None:
                return dict(seed=seed,status="no_matching_training_sentence",seconds=time.time()-t,
                            excluded_before_planning=True)
        params=task.play_once()["info"]
        if preview is not None:assert params==preview''')
    from warmexpert182 import install
    plain=script
    script=install(script)
    compile(script,copy.name,'exec')
    if copy.exists():
        assert copy.read_text()in (raw,plain,script)
        if copy.read_text()==script:return
    temp=copy.with_suffix('.pending')
    temp.write_text(script);temp.replace(copy)
if __name__=='__main__':
    stage()
