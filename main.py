
from src.physics import (
    gas_number_density,
    mean_free_path,
    radical_density,
    radical_flux,
    ion_density,
    ion_flux,
    ion_energy,
    surface_reaction_rate,
    surface_coverage,
    calculate_etch_rate
)

# Baseline process parameters
pressure = 30.0       # mTorr
power = 500.0         # W
temperature = 60.0    # Celsius
flow = 100.0          # sccm
etch_time = 5.0       # minutes

# Calculate physical quantities
n_g = gas_number_density(pressure)
mfp = mean_free_path(pressure)

n_F = radical_density(pressure, power, flow)
flux_F = radical_flux(pressure, power, flow)

n_i = ion_density(pressure, power)
flux_i = ion_flux(pressure, power)

energy = ion_energy(pressure, power)

k = surface_reaction_rate(temperature)

theta = surface_coverage(
    flux_F, flux_i, temperature
)

# Calculate etch rates
rates = calculate_etch_rate(
    pressure, power, temperature, flow
)

depth = rates["total_rate"] * etch_time

print("\n========== PROCESS PARAMETERS ==========")

print(f"Pressure:             {pressure} mTorr")
print(f"RF power:             {power} W")
print(f"Wafer temperature:    {temperature} C")
print(f"Gas flow:             {flow} sccm")

print("\n========== GAS AND PLASMA PHYSICS =======")

print(f"Gas density:          {n_g:.3e} m^-3")
print(f"Mean free path:       {mfp*1000:.3f} mm")
print(f"Radical density:      {n_F:.3e} m^-3")
print(f"Radical flux:         {flux_F:.3e} m^-2 s^-1")
print(f"Ion density:          {n_i:.3e} m^-3")
print(f"Ion flux:             {flux_i:.3e} m^-2 s^-1")
print(f"Ion energy:           {energy:.2f} eV")
print(f"Reaction rate:        {k:.2f} s^-1")
print(f"Surface coverage:     {theta*100:.2f}%")

print("\n========== ETCHING RESULTS =============")

print(
    f"Chemical etch rate:   "
    f"{rates['chemical_rate']:.2f} nm/min"
)

print(
    f"Physical etch rate:   "
    f"{rates['physical_rate']:.2f} nm/min"
)

print(
    f"Ion-enhanced rate:    "
    f"{rates['ion_enhanced_rate']:.2f} nm/min"
)

print(
    f"Total etch rate:      "
    f"{rates['total_rate']:.2f} nm/min"
)

print(f"Etching time:         {etch_time:.2f} min")
print(f"Total etch depth:     {depth:.2f} nm")
print("========================================")


# ==========================================
# SPATIAL WAFER SIMULATION
# ==========================================

from src.simulator import simulate_wafer
from src.visualization import plot_wafer

results = simulate_wafer(
    pressure_mTorr=pressure,
    power_W=power,
    temperature_C=temperature,
    flow_sccm=flow,
    etch_time=etch_time
)

print("\n========== WAFER SIMULATION ============")

print(
    f"Mean etch rate:      "
    f"{results['mean_rate']:.2f} nm/min"
)

print(
    f"Maximum etch rate:   "
    f"{results['max_rate']:.2f} nm/min"
)

print(
    f"Minimum etch rate:   "
    f"{results['min_rate']:.2f} nm/min"
)

print(
    f"Standard deviation:  "
    f"{results['std_rate']:.2f} nm/min"
)

print(
    f"Non-uniformity:      "
    f"{results['non_uniformity']:.2f}%"
)

print(
    f"Coeff. of variation: "
    f"{results['coefficient_variation']:.2f}%"
)

print(
    f"Mean etch depth:     "
    f"{results['mean_depth']:.2f} nm"
)

print("========================================")

# Verify wafer center agrees with original model
import numpy as np

assert np.isclose(
    results["max_rate"],
    rates["total_rate"]
), "Baseline etch rate mismatch!"

print("Baseline consistency test passed!")

# Generate scientific plots
plot_wafer(results)
