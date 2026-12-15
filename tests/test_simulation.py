import unittest

import numpy as np

from balllab.simulation import YPendulumParameters, simulate_y_pendulum


class SimulationTests(unittest.TestCase):
    def test_y_pendulum_returns_three_dimensional_node_and_ball(self):
        params = YPendulumParameters(duration_s=0.25, dt_s=0.001, drag_coefficient=0.0)
        result = simulate_y_pendulum(params)
        self.assertEqual(result.positions_m.shape, (251, 2, 3))
        self.assertEqual(result.velocities_mps.shape, (251, 2, 3))
        self.assertEqual(result.labels, ("节点", "摆球"))
        self.assertTrue(np.isfinite(result.positions_m).all())
        self.assertTrue(np.any(np.abs(result.positions_m[:, 1, 2] - result.positions_m[0, 1, 2]) > 1e-6))

    def test_strings_stay_close_to_their_rest_lengths(self):
        params = YPendulumParameters(duration_s=0.5, dt_s=0.001)
        result = simulate_y_pendulum(params)
        rest = np.array([string.rest_length_m for string in result.scene.strings])
        self.assertLess(float(np.max(np.abs(result.string_lengths_m - rest))), 0.003)

    def test_motor_is_a_physical_external_force(self):
        base = YPendulumParameters(duration_s=0.35, dt_s=0.001, drag_coefficient=0.0)
        driven = YPendulumParameters(
            duration_s=0.35,
            dt_s=0.001,
            drag_coefficient=0.0,
            motor_enabled=True,
            motor_force_N=0.03,
            motor_frequency_hz=35.0,
        )
        free_result = simulate_y_pendulum(base)
        driven_result = simulate_y_pendulum(driven)
        self.assertEqual(len(driven_result.scene.motors), 1)
        self.assertGreater(float(np.max(np.abs(driven_result.motor_power_W))), 0.0)
        self.assertGreater(
            float(np.max(np.abs(driven_result.positions_m[:, 1, 0] - free_result.positions_m[:, 1, 0]))),
            1e-7,
        )

    def test_unequal_arms_define_node_and_mirror_dynamics(self):
        def run(left, right, x):
            return simulate_y_pendulum(YPendulumParameters(
                left_upper_length_m=left, right_upper_length_m=right,
                initial_node_y_m=0.04, initial_node_vy_mps=0.12,
                initial_ball_x_m=x, duration_s=0.25, dt_s=0.001,
            ))

        original = run(0.30, 0.40, 0.06)
        mirror = run(0.40, 0.30, -0.06)
        np.testing.assert_allclose(original.string_lengths_m[0], [0.30, 0.40, 0.55])
        self.assertAlmostEqual(original.positions_m[0, 0, 0], -0.0875)
        for arm in original.scene.strings[:2]:
            delta = original.positions_m[0, 0] - arm.anchor_a_m
            self.assertAlmostEqual(np.dot(delta, original.velocities_mps[0, 0]), 0)
        np.testing.assert_allclose(original.positions_m * [-1, 1, 1], mirror.positions_m, atol=1e-12)
        self.assertLess(np.abs(original.string_lengths_m - [0.30, 0.40, 0.55]).max(), 0.003)

    def test_legacy_equal_arm_length_and_triangle_limits(self):
        params = YPendulumParameters(upper_length_m=0.31)
        self.assertEqual(params.upper_lengths_m, (0.31, 0.31))
        self.assertAlmostEqual(params.junction_geometry()[0], 0)
        for left, right in [(0.2, 0.2), (0.1, 0.6), (0.0, 0.3), (float("nan"), 0.4)]:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                YPendulumParameters(left_upper_length_m=left, right_upper_length_m=right).validate()
        with self.assertRaises(ValueError):
            YPendulumParameters(left_upper_length_m=0.15, right_upper_length_m=0.32,
                                initial_node_y_m=0.16).validate()

    def test_invalid_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate_y_pendulum(YPendulumParameters(upper_length_m=0.18, duration_s=0.1))
        with self.assertRaises(ValueError):
            simulate_y_pendulum(YPendulumParameters(initial_ball_x_m=0.6, duration_s=0.1))


if __name__ == "__main__":
    unittest.main()


