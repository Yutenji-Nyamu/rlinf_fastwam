"""Install the small, offline-readable sample gallery into the existing local site."""
from pathlib import Path
from pathlib import PurePosixPath
import shutil
import tarfile

base=Path(__file__).resolve().parents[1];site=Path('E:/robotwin-review-20261204/site-v2');dest=site/'new-samples'
with tarfile.open(base/'private/dec06-sampled-gallery.tar.gz') as archive:
    for item in archive:
        path=PurePosixPath(item.name)
        if not item.isfile() or path.is_absolute() or '..' in path.parts or path.suffix not in ('.html','.json','.webp','.jpg'):
            raise ValueError(item.name)
        file=dest.joinpath(*path.parts);file.parent.mkdir(parents=True,exist_ok=True)
        with archive.extractfile(item) as source,file.open('wb') as out:shutil.copyfileobj(source,out)
shutil.copy2(dest/'review.json',base/'public/random-collected-review-1206.json')
shutil.copy2(base/'gallery/local-review.html',site/'index.html')
