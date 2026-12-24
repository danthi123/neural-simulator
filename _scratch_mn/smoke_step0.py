import sys, pathlib; sys.path.insert(0,'.'); sys.path.insert(0,'_scratch_mn')
from brain.tests.test_sleep_write_stream import *
from brain.tests.test_sleep_write_stream import _life
from brain.cortex import Cortex, resolve_model
import hsw_step0 as S
from brain.eval.life_langguard import measure
c=Cortex(model_path=resolve_model("0.1b"),device="cpu")
t=iter(range(10**7)); clock.set(lambda: T0+next(t)*1e-3)
b=_life(pathlib.Path("_scratch_mn/work/smoke_a"),c,sleep_write_stream="heard")
base=[s.float() for s in b.base]
print(S.grad_engagement(b,n=6))
print(S.prod_kl(b.cortex,base,True), S.prod_kl(b.cortex,base,False), measure(b.cortex,base))
print(b.last_write_stream_record)
