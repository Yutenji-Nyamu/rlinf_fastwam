"""Use the verified 182 H160 server. Replace only the four-point RPC unpacker in this process."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
source=here.parents[1]/'eval182ext/eval142_policy.py'
orig=source.read_text()
src='        install_horizon(policy,resident)'
assert orig.count(src)==1
sys.path.insert(0,str(source.parent))
code=orig.replace(src,src+'\n        from free187 import pi_unpack\n        policy.unpack=pi_unpack')
sys.argv[0]=str(source)
exec(compile(code,str(source),'exec'),{'__file__':str(source),'__name__':'__main__'})
