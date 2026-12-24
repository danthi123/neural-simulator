import sys; sys.path.insert(0,'.')
from brain.tests.test_sleep_write_stream import *
from brain.tests.test_sleep_write_stream import _life, _talk
from brain.cortex import Cortex, resolve_model
c=Cortex(model_path=resolve_model("0.1b"),device="cpu")
import pathlib
t=iter(range(10**7)); clock.set(lambda: T0+next(t)*1e-3)
rs=[]
for i in range(3):
    b=_life(pathlib.Path(f"_scratch_mn/work/det{i}"),c)
    rs.append([x[0] for x in _talk(b)]); 
    clock.set(lambda: T0+next(t)*1e-3)
print(rs[0]==rs[1],rs[1]==rs[2]); print(rs)
