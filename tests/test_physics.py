
"""
Automated verification of the semiconductor
etching physics model.
"""

import unittest
import numpy as np

from src.physics import (
    gas_number_density,
    mean_free_path,
    radical_flux,
    ion_flux,
    ion_energy,
    surface_reaction_rate,
    surface_coverage,
    sputtering_yield,
    calculate_etch_rate
)

from src.simulator import simulate_wafer


class TestEtchingPhysics(unittest.TestCase):

    def test_gas_density(self):
        """Gas density increases with pressure."""
        self.assertGreater(
            gas_number_density(60),
            gas_number_density(30)
        )

    def test_mean_free_path(self):
        """Mean free path decreases with pressure."""
        self.assertLess(
            mean_free_path(60),
            mean_free_path(30)
        )

    def test_pressure_scaling(self):
        """Doubling pressure doubles gas density."""
        self.assertTrue(np.isclose(
            gas_number_density(60),
            2 * gas_number_density(30)
        ))

    def test_radical_flux(self):
        """Radical flux increases with RF power."""
        self.assertGreater(
            radical_flux(30, 800, 100),
            radical_flux(30, 200, 100)
        )

    def test_ion_flux(self):
        """Ion flux increases with RF power."""
        self.assertGreater(
            ion_flux(30, 800),
            ion_flux(30, 200)
        )

    def test_ion_energy(self):
        """Ion energy decreases with pressure."""
        self.assertLess(
            ion_energy(80, 500),
            ion_energy(20, 500)
        )

    def test_surface_reaction(self):
        """Reaction rate increases with temperature."""
        self.assertGreater(
            surface_reaction_rate(100),
            surface_reaction_rate(20)
        )

    def test_surface_coverage(self):
        """Surface coverage must lie between 0 and 1."""
        theta = surface_coverage(
            radical_flux(30, 500, 100),
            ion_flux(30, 500),
            60
        )

        self.assertGreaterEqual(theta, 0)
        self.assertLessEqual(theta, 1)

    def test_sputtering_threshold(self):
        """No physical sputtering below threshold."""
        self.assertEqual(sputtering_yield(20), 0)

    def test_etch_rate_positive(self):
        """Total etch rate must be positive."""
        rates = calculate_etch_rate(
            30, 500, 60, 100
        )

        self.assertGreater(rates["total_rate"], 0)

    def test_etch_rate_conservation(self):
        """Total rate equals sum of contributions."""
        rates = calculate_etch_rate(
            30, 500, 60, 100
        )

        total = (
            rates["chemical_rate"]
            + rates["physical_rate"]
            + rates["ion_enhanced_rate"]
        )

        self.assertTrue(np.isclose(
            total, rates["total_rate"]
        ))

    def test_wafer_center(self):
        """Wafer center agrees with baseline model."""
        rates = calculate_etch_rate(
            30, 500, 60, 100
        )

        wafer = simulate_wafer(
            30, 500, 60, 100
        )

        center = wafer["etch_rate_map"][100, 100]

        self.assertTrue(np.isclose(
            center, rates["total_rate"]
        ))

    def test_perfect_uniformity(self):
        """Constant flux gives zero non-uniformity."""
        wafer = simulate_wafer(
            30, 500, 60, 100,
            alpha_F=0,
            alpha_i=0
        )

        self.assertTrue(np.isclose(
            wafer["non_uniformity"], 0
        ))

    def test_etch_depth(self):
        """Etch depth scales with etching time."""
        wafer1 = simulate_wafer(
            30, 500, 60, 100,
            etch_time=5
        )

        wafer2 = simulate_wafer(
            30, 500, 60, 100,
            etch_time=10
        )

        self.assertTrue(np.isclose(
            wafer2["mean_depth"],
            2 * wafer1["mean_depth"]
        ))


if __name__ == "__main__":
    unittest.main()
