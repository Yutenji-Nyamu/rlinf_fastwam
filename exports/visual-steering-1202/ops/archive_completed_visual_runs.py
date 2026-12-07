"""Relocate four closed visual-steering inputs/checkpoints on SZ1, preserving their original paths."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


BASE = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/data2/chenyiteng/visual-steering-20261203/archives')
SOURCES = {
    'a2b-dec02': Path('/data/chenyiteng/datasets/visual-steering-20261202'),
    'sidney-sft-acceptance': Path('/data/chenyiteng/results/visual-steering-20261202/sidney_visual_acceptance'),
    'grpo-time256': Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints'),
    'grpo-time256-fp32': Path('/home/chenyiteng/results/bottle-time256-fp32-56/bottles-stage-grpo/checkpoints'),
}


def open_writer(root):
    prefix = str(root) + '/'
    for process in Path('/proc').iterdir():
        try:
            if not process.name.isdigit() or process.stat().st_uid != os.getuid():
                continue
            for fd in (process/'fd').iterdir():
                try:
                    if os.readlink(fd).startswith(prefix):
                        info = (process/'fdinfo'/fd.name).read_text().splitlines()
                        flags = next(s.split()[1] for s in info if s.startswith('flags:'))
                        if int(flags, 8) & os.O_ACCMODE != os.O_RDONLY:
                            return int(process.name)
                except (FileNotFoundError, PermissionError):
                    continue
        except (FileNotFoundError, PermissionError):
            continue


def verify(source, dest):
    # Checks content, file metadata, hard links and unexpected entries, without altering either tree.
    check = subprocess.run(['rsync','-aHnc','--delete','--itemize-changes',str(source)+'/',str(dest)+'/'],
                           stdout=subprocess.PIPE, check=True)
    if check.stdout.strip():
        raise ValueError(f'Archive verification differs for {source}: {check.stdout[:200]!r}')


def free():
    return {p: round(shutil.disk_usage(p).free/2**30, 2) for p in ('/home','/data','/data2')}


def save(path, data):
    tmp = path.with_suffix('.next')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def relocate(key, source, report):
    dest = ARCHIVE/key
    swap = source.with_name('.'+source.name+'.visual-archive-swap')
    if source.is_symlink() and source.resolve(strict=True) == dest:
        if not swap.exists():
            return report.get(key, {'destination':str(dest),'state':'archived'})
        if swap.is_symlink() or not swap.is_dir():
            raise ValueError(f'Unexpected swap entry {swap}')
        verify(swap,dest)
    else:
        if source.is_symlink() or source.resolve(strict=True) != source or not source.is_dir():
            raise ValueError(source)
        if os.path.lexists(swap) and (not swap.is_symlink() or swap.resolve() != dest):
            raise ValueError(f'Unexpected swap entry {swap}')
        if source.stat().st_uid != os.getuid() or open_writer(source):
            raise ValueError(f'Archive source in use or not owned: {source}')
        if any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError(f'Relative links require review before relocating {source}')
        dest.mkdir(exist_ok=True)
        if dest.resolve() != dest or dest.stat().st_uid != os.getuid():
            raise ValueError(dest)
        subprocess.run(['rsync','-aHS','--partial',str(source)+'/',str(dest)+'/'],check=True)
        verify(source,dest)
        if open_writer(source):
            raise ValueError(f'Archive source acquired a writer: {source}')
        if not swap.is_symlink():
            swap.symlink_to(dest, target_is_directory=True)
        # Exchange the old directory with its verified link in one filesystem operation.
        exchange = ctypes.CDLL(None,use_errno=True).renameat2
        if exchange(-100,os.fsencode(source),-100,os.fsencode(swap),2) != 0:
            raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    if not source.is_symlink() or source.resolve(strict=True) != dest or swap.is_symlink() or not swap.is_dir():
        raise ValueError(f'Unexpected after exchange: {source}')
    size = int(subprocess.check_output(['du','-sx','-B1',str(swap)]).split()[0])
    files = sum(p.is_file() for p in dest.rglob('*'))
    checkpoints = sorted(p.name for p in dest.rglob('global_step_*') if p.is_dir())
    shutil.rmtree(swap)
    return dict(source=str(source),destination=str(dest),allocated_bytes=size,files=files,
                checkpoint_directories=checkpoints,rsync_checksum_verified=True,path_resolves_via_link=True,
                state='archived',completed=time.strftime('%F %T %z'))


if __name__ == '__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--apply',action='store_true',required=True)
    args.parse_args()
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    if ARCHIVE.resolve()!=ARCHIVE or ARCHIVE.stat().st_dev!=Path('/data2').stat().st_dev:
        raise ValueError(ARCHIVE)
    receipt=BASE/'results/completed-run-storage-1207.json'
    with (ARCHIVE/'.relocation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        report=json.loads(receipt.read_bytes()) if receipt.is_file() else dict(free_before_gib=free(),runs={})
        for key,source in SOURCES.items():
            report.update(current=key,active=True)
            save(receipt,report)
            report['runs'][key]=relocate(key,source,report['runs'])
            report['free_after_gib']=free()
            save(receipt,report)
            print(key,report['runs'][key],flush=True)
        report.update(current=None,active=False)
        save(receipt,report)
