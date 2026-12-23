"""g5c6 under the current plugins/tfm.py: SlotLearner.__init__ (g5/c6.py) predates tfm's default-OFF `cool` attribute
(commit 73ed640c0) and never sets it, so _lr() raises AttributeError. This wrapper sets cool=None (= OFF, the
behaviour of the 16M run) and otherwise re-exports g5/c6.py unchanged."""
import importlib.util, os
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g5", "c6.py")
_s = importlib.util.spec_from_file_location("gs_g5_c6", _p)
c6 = importlib.util.module_from_spec(_s); _s.loader.exec_module(c6)
_init = c6.SlotLearner.__init__
def _init2(self, *a, **k):
    _init(self, *a, **k)
    self.cool = None
c6.SlotLearner.__init__ = _init2
build = c6.build
for _n in dir(c6):
    if not _n.startswith("__") and _n not in globals():
        globals()[_n] = getattr(c6, _n)
