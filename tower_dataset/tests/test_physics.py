import unittest

import numpy as np

from tower_dataset.config import resolve_config
from tower_dataset.geometry import Block, validate_scene
from tower_dataset.stack import sample_stack
from tower_dataset.overhang import available_layers, legal_placement, propose_overhang
from tower_dataset.simulation import simulate, label_scene


def block(x, z, size=(1, 1, 1), y=0):
    return Block(np.array([x, y, z], dtype=float), np.array([0., 0., 0., 1.]), np.array(size, dtype=float))


class GeometryTests(unittest.TestCase):
    def test_overhang_does_not_backfill_against_existing_ceiling(self):
        # Source OverhangTower excludes top-face contact with an existing floor.
        prefix = [block(0, .3, (1.8, .6, .6)), block(0, .9, (.6, .6, .6)),
                  block(0, 1.5, (1.8, .6, .6))]
        self.assertFalse(legal_placement(prefix, block(.65, .9, (.6, .6, .6))))

    def test_overhang_excludes_side_touching_existing_same_layer(self):
        prefix = [block(0, .3, (1.8, .6, .6)), block(-.3, .9, (.6, .6, .6))]
        self.assertFalse(legal_placement(prefix, block(.3, .9, (.6, .6, .6))))

    def test_first_overhang_block_obeys_height_limit(self):
        c = resolve_config({"sampler": "overhang", "sampling": {"max_height": .1}})
        with self.assertRaises(ValueError):
            propose_overhang(np.random.default_rng(0), [], 0, c)

    def test_overhang_contact_gap_and_collision(self):
        prefix = [block(-1, .5), block(1, .5)]
        self.assertFalse(legal_placement(prefix, block(0, 1.5, (.5, 1, 1))))
        self.assertTrue(legal_placement(prefix, block(0, 1.5, (2, 1, 1))))
        self.assertFalse(legal_placement(prefix, block(-1, 1)))
        prefix.append(block(-1, 1.5))
        self.assertTrue(legal_placement(prefix, block(1, 1.5)))
        self.assertFalse(legal_placement(prefix, block(-1, 1.5)))
        self.assertEqual(available_layers(prefix, 1, 100), [1., 2.])

    def test_stack_seed_contact_and_scene_validation(self):
        c = resolve_config({"sampler": "stack"})
        a = sample_stack(np.random.default_rng(3), 3, c)
        b = sample_stack(np.random.default_rng(3), 3, c)
        validate_scene(a, c)
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first.pos, second.pos)
        self.assertEqual([float(x.pos[2]) for x in a], [.75, 2.25, 3.75])
        with self.assertRaises(ValueError):
            validate_scene([block(0, .5), block(0, 1)], c)
        with self.assertRaises(ValueError):
            validate_scene([block(0, 2)], c)

    def test_overhang_proposal_can_use_lower_layer(self):
        c = resolve_config({"sampler": "overhang", "sampling": {
            "sizes": [[.6, .6, .6]], "type_weights": [1], "layer_height": .6,
            "position_u": {"type": "constant", "value": .5}, "layer_bias": -100}})
        prefix = [block(0, .3, (1.8, .6, .6)), block(-.6, .9, (.6, .6, .6))]
        candidate = propose_overhang(np.random.default_rng(2), prefix, 0, c)
        self.assertAlmostEqual(candidate.pos[2], .9)
        self.assertTrue(legal_placement(prefix, candidate))


class PhysicsTests(unittest.TestCase):
    def test_actual_export_units_ground_and_reproducibility(self):
        c = resolve_config({"sampler": "stack", "export": {"duration": .08}})
        blocks = [block(0, .5)]
        traj, ncon, xml_hash = simulate(blocks, c)
        self.assertEqual(traj.shape, (80, 2, 17))
        self.assertEqual(traj.dtype, np.float64)
        np.testing.assert_array_equal(traj[:, 0, :3], np.tile([0, 0, -.5], (80, 1)))
        np.testing.assert_array_equal(traj[0, 1, 3:7], [0, 0, 0, 1])
        np.testing.assert_array_equal(traj[0, 1, 7:11], [1, 1, 1, 1])
        np.testing.assert_array_equal(traj[0, :, 11:], 0)
        np.testing.assert_array_equal(traj[:, 0, 11:], 0)
        np.testing.assert_allclose(np.linalg.norm(traj[:, :, 3:7], axis=-1), 1, atol=1e-12)
        self.assertTrue(np.isfinite(traj).all())
        self.assertEqual(ncon.shape, (80,))
        self.assertEqual(len(xml_hash), 16)
        self.assertEqual(label_scene(traj, c), "stable")
        np.testing.assert_array_equal(simulate(blocks, c)[0], traj)

    def test_free_fall_pose_and_world_velocity_have_same_timestamp(self):
        # A supported but strongly overhanging top block falls sideways.
        c = resolve_config({"sampler": "stack", "export": {"duration": .4}})
        blocks = [block(0, .5), block(.9, 1.5)]
        traj, _, _ = simulate(blocks, c)
        self.assertEqual(label_scene(traj, c), "unstable")
        dt = .001
        derivative = (traj[102, 2, :3] - traj[100, 2, :3]) / (2 * dt)
        np.testing.assert_allclose(derivative, traj[101, 2, 11:14], atol=.015)
        self.assertGreater(np.linalg.norm(traj[-1, 2, 14:17]), .1)
