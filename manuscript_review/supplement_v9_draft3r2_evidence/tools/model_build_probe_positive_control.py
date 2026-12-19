"""W-v9j: positive control of model_build_probe.py: constructs exactly one ConcreteModel and one AbstractModel (no
solve); the probe must report 2."""
import pyomo.environ as pe

pe.ConcreteModel()
pe.AbstractModel()
