import os,time,json,subprocess
from volumes187 import sample,R,job,read
for i in range(65):
    v=sample()
    v['step']=[read(f)['step'] for f in sorted(job.glob('train143-?.json'))]
    st=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True)
    v['cards']=[[float(k)for k in line.split(',')]for line in st.splitlines()]
    print(json.dumps(v),flush=True)
    time.sleep(2)