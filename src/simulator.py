
"""
Spatial simulation of semiconductor plasma etching
across a 300 mm silicon wafer.
"""

import numpy as np

from src.constants import WAFER_RADIUS

from src.physics import (
    radical_flux,
    ion_flux,
    ion_energy,
    etch_rate_from_fluxes
)


def simulate_wafer(
    pressure_mTorr,
    power_W,
    temperature_C,
    flow_sccm,
    etch_time=5.0,
    grid_size=201,
    alpha_F=0.15,
    alpha_i=0.25
):
    """Simulate spatial etching across a silicon wafer."""

    # ==========================================
    # 1. CREATE WAFER GEOMETRY
    # ==========================================

    x = np.linspace(
        -WAFER_RADIUS, WAFER_RADIUS, grid_size
    )

    y = np.linspace(
        -WAFER_RADIUS, WAFER_RADIUS, grid_size
    )

    X, Y = np.meshgrid(x, y)

    # Radial distance from wafer center
    r = np.sqrt(X**2 + Y**2)

    # Identify points inside the circular wafer
    mask = r <= WAFER_RADIUS

    # Normalized radial distance
    r_normalized = np.clip(
        r / WAFER_RADIUS, 0.0, 1.0
    )

    # ==========================================
    # 2. BASELINE PARTICLE FLUXES
    # ==========================================

    flux_F_center = radical_flux(
        pressure_mTorr, power_W, flow_sccm
    )

    flux_i_center = ion_flux(
        pressure_mTorr, power_W
    )

    energy = ion_energy(
        pressure_mTorr, power_W
    )

    # ==========================================
    # 3. SPATIAL FLUX DISTRIBUTIONS
    # ==========================================

    flux_F_local = flux_F_center * (
        1.0 - alpha_F * r_normalized**2
    )

    flux_i_local = flux_i_center * (
        1.0 - alpha_i * r_normalized**2
    )

    # ==========================================
    # 4. LOCAL ETCH RATE
    # ==========================================

    rates = etch_rate_from_fluxes(
        flux_F_local,
        flux_i_local,
        energy,
        temperature_C
    )

    etch_rate_map = rates["total_rate"]

    # Remove points outside the wafer
    etch_rate_map = np.where(
        mask, etch_rate_map, np.nan
    )

    # ==========================================
    # 5. ETCH DEPTH DISTRIBUTION
    # ==========================================

    etch_depth_map = etch_rate_map * etch_time

    # ==========================================
    # 6. WAFER PERFORMANCE METRICS
    # ==========================================

    mean_rate = np.nanmean(etch_rate_map)
    max_rate = np.nanmax(etch_rate_map)
    min_rate = np.nanmin(etch_rate_map)
    std_rate = np.nanstd(etch_rate_map)

    non_uniformity = (
        (max_rate - min_rate)
        / (2.0 * mean_rate)
    ) * 100.0

    coefficient_variation = (
        std_rate / mean_rate
    ) * 100.0

    return {
        "X": X,
        "Y": Y,
        "r": r,
        "mask": mask,
        "etch_rate_map": etch_rate_map,
        "etch_depth_map": etch_depth_map,
        "mean_rate": mean_rate,
        "max_rate": max_rate,
        "min_rate": min_rate,
        "std_rate": std_rate,
        "non_uniformity": non_uniformity,
        "coefficient_variation": coefficient_variation,
        "mean_depth": np.nanmean(etch_depth_map)
    }
