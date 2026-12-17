# local stub so causalab.methods.* imports without pyvene (no interventions run locally)
class _D:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return _D
def __getattr__(name):
    return _D
