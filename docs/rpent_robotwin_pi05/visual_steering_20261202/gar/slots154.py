"""Apply the verified two-card strategy as the next weight acquires its model service."""
from lanes154 import *
trial()
for step in [50000,45000]:
    target=S/f'runtime-global_step_{step}'
    for _ in range(60*60*8):
        if (target/'styles.json').exists():
            if list(target.glob('lane-*.log')):
                print('already launched',step,flush=True)
            else:apply(target)
            break
        time.sleep(1)
    else:raise TimeoutError(step)
    while not (target/'verified.json').is_file():
        if len(list(target.glob('lane-*.log')))==16:
            print('16 lanes',step,time.time(),flush=True);break
        time.sleep(4)
