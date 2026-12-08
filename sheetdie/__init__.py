"""sheetdie: flow, heat transfer and design of coat-hanger sheet dies, learned by computing.

The core (rheology, channel, tdie, coathanger, thermal) needs NumPy only.  `reference` holds the more complete
solutions used in the checks (SciPy); `plotting` holds the figure style (Matplotlib).
"""
from .rheology import PowerLaw, CarreauYasuda, CarreauArrhenius
from .channel import (slit_flux_power_law, slit_wall_shear_rate_power_law, slit_gradient_power_law,
                      slit_velocity_power_law, pipe_flux_power_law, pipe_wall_shear_rate_power_law,
                      pipe_gradient_power_law, slit_flux, pipe_flux, slit_gradient, pipe_gradient,
                      slit_velocity, simpson_weights, FluxTable)
from .tdie import solve_tdie, tdie_newtonian, TDieResult, solve_manifold_die
from .coathanger import design_constant_stress, ConstantStressDesign, throughput_response
from .thermal import (MeltThermal, gap_grid, march_gap, slit_profile, nusselt, thomas, march_coupled, CoupledSlit,
                      march_averaged, AveragedSlit)

__version__ = "1.0.0"

__all__ = ["PowerLaw", "CarreauYasuda", "CarreauArrhenius", "slit_flux_power_law", "slit_wall_shear_rate_power_law",
           "slit_gradient_power_law", "slit_velocity_power_law", "pipe_flux_power_law",
           "pipe_wall_shear_rate_power_law", "pipe_gradient_power_law", "slit_flux", "pipe_flux",
           "slit_gradient", "pipe_gradient", "slit_velocity", "simpson_weights", "FluxTable",
           "solve_tdie", "tdie_newtonian", "TDieResult",
           "solve_manifold_die", "design_constant_stress", "ConstantStressDesign", "throughput_response",
           "MeltThermal", "gap_grid", "march_gap", "slit_profile", "nusselt", "thomas",
           "march_coupled", "CoupledSlit", "march_averaged", "AveragedSlit"]
