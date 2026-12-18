"""Release checks requiring no catalog download, model training or GPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from galaxy10.protocol import CELL_COUNTS, FAMILIES, read_manifest


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.manifest = read_manifest(ROOT / "docs/galaxy10/class-complete-filter.json")

    def test_plan_without_scientific_packages(self):
        output = subprocess.check_output(
            [sys.executable, "-S", str(ROOT / "scripts/reproduce_galaxy10.py"), "--plan"],
            cwd=ROOT, text=True,
        )
        for family in FAMILIES:
            seeds = self.manifest["families"][family]["kept"]
            self.assertIn(family + " " + " ".join(map(str, seeds)), output)
        self.assertIn("1660", output)

    def test_experiment_grid_matches_published_cells(self):
        from galaxy10.grid import configurations
        from galaxy10_contrasts import REFERENCE, key, load_scores
        expected = load_scores(REFERENCE)
        jobs = {}
        for family in FAMILIES:
            cells = list(configurations(family))
            self.assertEqual(len(cells), CELL_COUNTS[family])
            for cell in cells:
                k = key(cell["family"], cell)
                self.assertNotIn(k, jobs)
                jobs[k] = self.manifest["families"][family]["kept"]
        self.assertEqual(jobs, {k: sorted(scores) for k, scores in expected.items()})

    def test_refuses_nonempty_destination_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "summary.json"
            marker.write_text("protected")
            proc = subprocess.run(
                [sys.executable, "-S", str(ROOT / "scripts/reproduce_galaxy10.py"), "--out", tmp],
                text=True, capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("empty", proc.stderr)
            self.assertEqual(marker.read_text(), "protected")

    def test_wrong_screen_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self.manifest
            data["families"]["shared"]["kept"][-1] += 1
            path = Path(tmp) / "screen.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read_manifest(path)

    def test_scan_stops_at_tenth_success_and_replay_skips_rejections(self):
        from galaxy10.experiment import retained
        for family in FAMILIES:
            group = self.manifest["families"][family]
            passed = {row["seed"] for row in group["records"] if row["kept"]}
            calls = []

            def build(name, seed):
                self.assertEqual(name, family)
                calls.append(seed)
                return [seed] if seed in passed else []

            self.assertEqual([s for s, _ in retained(family, None, build)], group["kept"])
            self.assertEqual(calls, list(range(42, group["kept"][-1] + 1)))
            calls.clear()
            self.assertEqual([s for s, _ in retained(family, self.manifest, build)], group["kept"])
            self.assertEqual(calls, group["kept"])
            with self.assertRaisesRegex(ValueError, "Coverage mismatch"):
                list(retained(family, self.manifest, lambda name, seed: []))

    def test_rebuild_embedded_archive_from_seed_records(self):
        from unittest.mock import patch
        from galaxy10.experiment import summarize
        from galaxy10_contrasts import METRICS, REFERENCE, load_scores
        expected = load_scores(REFERENCE)
        rows = [(k, dict(zip(METRICS, pair), seed=s))
                for k, scores in expected.items() for s, pair in scores.items()]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            target = directory / "summary.json"
            with patch("galaxy10.experiment.trajectories", return_value=reversed(rows)):
                data = summarize(directory, self.manifest["families"])
                target.write_text(json.dumps(data))
                self.assertEqual(load_scores(target), expected)
            for bad in (rows[:-1], rows + [rows[0]]):
                with patch("galaxy10.experiment.trajectories", return_value=bad):
                    with self.assertRaises(ValueError):
                        summarize(directory, self.manifest["families"])


if __name__ == "__main__":
    unittest.main()
