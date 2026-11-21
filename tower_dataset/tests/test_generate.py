import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tower_dataset.generate import generate


class GenerationTests(unittest.TestCase):
    def test_both_samplers_export_actual_count_and_aligned_data(self):
        with tempfile.TemporaryDirectory() as root:
            for mode in ("stack", "overhang"):
                config = {"sampler": mode, "output_root": root, "block_counts": [1, 2, 3],
                          "scenes_per_count": 1, "export": {"duration": .08}, "max_attempts": 40}
                path = generate(config)
                rows = list(csv.DictReader((path / "manifest.csv").read_text().splitlines()))
                self.assertEqual(sorted(int(r["n_blocks"]) for r in rows), [1, 2, 3])
                for r in rows:
                    traj = np.load(path / (r["scene_name"] + ".npy"))
                    aligned = np.load(path / (r["scene_name"] + "_aligned.npy"))
                    self.assertEqual(traj.shape, (80, int(r["n_blocks"])+1, 17))
                    np.testing.assert_array_equal(
                        traj[:, 1:, 7:10], np.broadcast_to([.5, 1., 1.5], traj[:, 1:, 7:10].shape))
                    np.testing.assert_array_equal(aligned, traj[::40])
                    self.assertEqual(np.load(path / "ncon" / (r["scene_name"] + ".npy")).shape, (80,))
                    self.assertEqual(int(r["scene_name"].split("_")[2]), int(r["n_blocks"]))
                    self.assertEqual(len(json.loads(r["blocks"])), int(r["n_blocks"]))
                self.assertEqual(np.load(path / "_rows.npy", allow_pickle=False).shape, (3,))
                self.assertEqual(json.loads((path / "status.json").read_text())["state"], "complete")
                with self.assertRaises(FileExistsError):
                    generate(config)

    def test_reproducible_runs(self):
        with tempfile.TemporaryDirectory() as root:
            for mode in ("stack", "overhang"):
                c = {"sampler": mode, "output_root": root, "block_counts": [2],
                     "scenes_per_count": 1, "export": {"duration": .08}, "max_attempts": 40}
                a = generate({**c, "dataset_name": mode + "_a"})
                b = generate({**c, "dataset_name": mode + "_b"})
                scene = next(f for f in a.glob("*.npy") if f.name != "_rows.npy" and "_aligned" not in f.name)
                np.testing.assert_array_equal(np.load(scene), np.load(b / scene.name))

    def test_unreachable_label_quota_leaves_failure_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            c = {"sampler": "stack", "output_root": root, "block_counts": [1],
                 "scenes_per_count": 1, "max_attempts": 2, "labels": {"allow": ["unstable"]},
                 "export": {"duration": .08}}
            with self.assertRaisesRegex(RuntimeError, "quota"):
                generate(c)
            path = Path(root) / "stack"
            status = json.loads((path / "status.json").read_text())
            self.assertEqual(status["state"], "failed")
            self.assertEqual(status["simulations"], 2)
            self.assertEqual(status["rejections"]["label_filter"], 2)
            self.assertTrue((path / "manifest.csv").exists())

    def test_invalid_geometry_is_bounded_and_counted(self):
        with tempfile.TemporaryDirectory() as root:
            c = {"sampler": "stack", "output_root": root, "block_counts": [2],
                 "scenes_per_count": 1, "max_attempts": 2,
                 "sampling": {"placement_attempts": 2,
                              "offset_x": {"type": "constant", "value": 100}},
                 "export": {"duration": .08}}
            with self.assertRaisesRegex(RuntimeError, "quota"):
                generate(c)
            status = json.loads((Path(root) / "stack" / "status.json").read_text())
            self.assertEqual(status["paths"], 2)
            self.assertEqual(status["simulations"], 0)
            self.assertEqual(status["rejections"]["placement"], 2)

    def test_overhang_stable_prefix_continues_when_label_filtered(self):
        with tempfile.TemporaryDirectory() as root:
            path = generate({"sampler": "overhang", "output_root": root, "block_counts": [2],
                             "scenes_per_count": 1, "max_attempts": 10,
                             "labels": {"allow": ["unstable"]}, "export": {"duration": 1.0},
                             "sampling": {"type_sequence": [0, 0],
                                          "position_u": {"type": "constant", "value": .95}}})
            rows = list(csv.DictReader((path / "manifest.csv").read_text().splitlines()))
            self.assertEqual([(int(r["n_blocks"]), r["label"]) for r in rows], [(2, "unstable")])
