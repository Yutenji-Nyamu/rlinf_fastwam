"""Read-only inventory for expert checkpoints. Never publish weights in data archives."""
from paired_runs_archive import ROOTS, checkpoints, read
REL='actor/model_state_dict/full_weights.pt'
FAST=ROOTS['drawer'].parent/'size-ranking-1207'
BASE=FAST/'eval192/action-expert-raw/step-46000'/REL
def files(job):
    j=ROOTS['sorting']/job
    export={int(p.parent.name[12:]):p.parent for p in j.glob('evaluation-weights/global_step_*/inference-only.json')}
    export.update(dict(checkpoints(j)))
    if job=='action-expert-raw':
        for parent in (FAST/job,FAST/'eval192'/job):
            for p in parent.glob('*/size_policy.json'):
                if (p.parent/REL).exists():export[read(p)['step']]=p.parent
    return export

if __name__=='__main__':
    for job in ('action-expert-raw','raw'):
        print(job,sorted(files(job)))
