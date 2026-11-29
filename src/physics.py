
"""
Reduced-order physics model for SF6 plasma
etching of a silicon wafer.
"""

import numpy as np

from src.constants import (
    K_B,
    E_CHARGE,
    AMU,
    F_MASS,
    GAS_TEMPERATURE,
    COLLISION_CROSS_SECTION,
    SI_NUMBER_DENSITY,
    MTORR_TO_PA,
    MPS_TO_NM_MIN
)


# ==========================================
# 1. GAS NUMBER DENSITY
# ==========================================

def gas_number_density(pressure_mTorr):
    """Calculate gas number density (particles/m^3)."""

    pressure_pa = pressure_mTorr * MTORR_TO_PA

    return pressure_pa / (K_B * GAS_TEMPERATURE)


# ==========================================
# 2. MEAN FREE PATH
# ==========================================

def mean_free_path(pressure_mTorr):
    """Calculate average collision distance (m)."""

    n_g = gas_number_density(pressure_mTorr)

    return 1.0 / (
        np.sqrt(2) * n_g * COLLISION_CROSS_SECTION
    )


# ==========================================
# 3. FLUORINE RADICAL DENSITY
# ==========================================

def radical_density(pressure_mTorr, power_W, flow_sccm):
    """Estimate fluorine radical density (particles/m^3)."""

    n_g = gas_number_density(pressure_mTorr)

    # Power-dependent dissociation
    dissociation = 0.15 * (
        1.0 - np.exp(-power_W / 400.0)
    )

    # Gas supply saturation
    flow_factor = flow_sccm / (flow_sccm + 50.0)

    # Effective pressure-dependent radical loss
    pressure_factor = 1.0 / (
        1.0 + pressure_mTorr / 100.0
    )

    return (
        n_g
        * dissociation
        * flow_factor
        * pressure_factor
    )


# ==========================================
# 4. FLUORINE RADICAL FLUX
# ==========================================

def radical_flux(pressure_mTorr, power_W, flow_sccm):
    """Calculate radical flux (particles/m^2/s)."""

    n_F = radical_density(
        pressure_mTorr, power_W, flow_sccm
    )

    thermal_velocity = np.sqrt(
        8.0 * K_B * GAS_TEMPERATURE
        / (np.pi * F_MASS)
    )

    return 0.25 * n_F * thermal_velocity


# ==========================================
# 5. ION DENSITY
# ==========================================

def ion_density(pressure_mTorr, power_W):
    """Estimate positive ion density (ions/m^3)."""

    reference_density = 1.0e16

    power_factor = (power_W / 500.0)**0.8

    pressure_factor = 1.0 / (
        1.0 + pressure_mTorr / 150.0
    )

    return (
        reference_density
        * power_factor
        * pressure_factor
    )


# ==========================================
# 6. ION FLUX
# ==========================================

def ion_flux(pressure_mTorr, power_W):
    """Estimate ion flux using Bohm velocity."""

    n_i = ion_density(pressure_mTorr, power_W)

    electron_temperature_eV = 3.0

    # Effective SF5+ ion mass
    ion_mass = 127.0 * AMU

    bohm_velocity = np.sqrt(
        electron_temperature_eV
        * E_CHARGE / ion_mass
    )

    return n_i * bohm_velocity


# ==========================================
# 7. ION BOMBARDMENT ENERGY
# ==========================================

def ion_energy(pressure_mTorr, power_W):
    """Estimate ion bombardment energy (eV)."""

    reference_energy = 150.0

    power_factor = (power_W / 500.0)**0.5

    pressure_factor = 1.0 / (
        1.0 + pressure_mTorr / 50.0
    )

    return (
        reference_energy
        * power_factor
        * pressure_factor
    )


# ==========================================
# 8. SURFACE REACTION RATE
# ==========================================

def surface_reaction_rate(temperature_C):
    """Calculate Arrhenius reaction rate (1/s)."""

    temperature_K = temperature_C + 273.15

    activation_energy_eV = 0.20
    pre_exponential = 1.0e5

    activation_energy_J = (
        activation_energy_eV * E_CHARGE
    )

    return pre_exponential * np.exp(
        -activation_energy_J
        / (K_B * temperature_K)
    )


# ==========================================
# 9. FLUORINE SURFACE COVERAGE
# ==========================================

def surface_coverage(flux_F, flux_i, temperature_C):
    """Calculate fractional fluorine surface coverage."""

    site_density = 7.0e18
    sticking_coefficient = 0.10

    adsorption = (
        sticking_coefficient * flux_F / site_density
    )

    reaction = surface_reaction_rate(temperature_C)

    ion_removal = 0.5 * flux_i / site_density

    return adsorption / (
        adsorption + reaction + ion_removal
    )


# ==========================================
# 10. PHYSICAL SPUTTERING YIELD
# ==========================================

def sputtering_yield(energy_eV):
    """Estimate silicon atoms removed per ion."""

    threshold_energy = 30.0

    return 0.02 * max(
        np.sqrt(energy_eV)
        - np.sqrt(threshold_energy),
        0.0
    )


# ==========================================
# 11. ION-ENHANCED ETCHING YIELD
# ==========================================

def ion_enhanced_yield(energy_eV):
    """Estimate ion-enhanced silicon removal yield."""

    threshold_energy = 10.0

    return 0.20 * max(
        np.sqrt(energy_eV)
        - np.sqrt(threshold_energy),
        0.0
    )



# ==========================================
# 12. TOTAL ETCH RATE
# ==========================================

def etch_rate_from_fluxes(
    flux_F,
    flux_i,
    energy,
    temperature_C
):
    """Calculate etch rate from local particle fluxes."""

    theta = surface_coverage(
        flux_F, flux_i, temperature_C
    )

    k = surface_reaction_rate(temperature_C)

    site_density = 7.0e18

    # Chemical etching
    chemical = k * site_density * theta / 4.0

    # Physical sputtering
    physical = flux_i * sputtering_yield(energy)

    # Ion-enhanced chemical etching
    ion_enhanced = (
        flux_i * ion_enhanced_yield(energy) * theta
    )

    conversion = MPS_TO_NM_MIN / SI_NUMBER_DENSITY

    return {
        "chemical_rate": chemical * conversion,
        "physical_rate": physical * conversion,
        "ion_enhanced_rate": ion_enhanced * conversion,
        "total_rate": (
            chemical + physical + ion_enhanced
        ) * conversion
    }


def calculate_etch_rate(
    pressure_mTorr,
    power_W,
    temperature_C,
    flow_sccm
):
    """Calculate baseline etch rate (nm/min)."""

    flux_F = radical_flux(
        pressure_mTorr, power_W, flow_sccm
    )

    flux_i = ion_flux(
        pressure_mTorr, power_W
    )

    energy = ion_energy(
        pressure_mTorr, power_W
    )

    return etch_rate_from_fluxes(
        flux_F,
        flux_i,
        energy,
        temperature_C
    )

