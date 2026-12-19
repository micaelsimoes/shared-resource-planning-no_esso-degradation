"""W-v9j: model-build probe (zero solves). Counts every Pyomo model construction (pyomo.core.base.PyomoModel.Model
.__init__, which ConcreteModel and AbstractModel both call) while running one writer exactly as from the command line
(runpy, __main__), then prints the count and the writer's exit code to stderr's last line and exits with the writer's
code. The writers' own guards (SolveProfileGuard, pickle block) are untouched and still verify 0 solves / 0 loads.
Usage: python model_build_probe.py WRITER.py [writer arguments...]   (run from the repository root)
"""
import runpy
import sys

from pyomo.core.base.PyomoModel import Model

N = {'model_init': 0}
_orig = Model.__init__


def _counting_init(self, *a, **k):
    N['model_init'] += 1
    return _orig(self, *a, **k)


Model.__init__ = _counting_init
script = sys.argv[1]
sys.argv = sys.argv[1:]
rc = 0
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
print(f'model_build_probe: {script}: Pyomo model constructions {N["model_init"]}; writer exit {rc}', file=sys.stderr)
sys.exit(rc)
