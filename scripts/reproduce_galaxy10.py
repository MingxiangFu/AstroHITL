"""Run the Galaxy10 shared-test benchmark on one CUDA device."""
import argparse
import os
from pathlib import Path
import sys

from galaxy10.grid import configurations
from galaxy10.protocol import FAMILIES, HOLDOUT, REPEATS, TEST_SEED, read_manifest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/galaxy10_dedup"
MANIFEST = ROOT / "docs/galaxy10/class-complete-filter.json"


def plan():
    groups = read_manifest(MANIFEST)["families"]
    print(f"Shared test: {HOLDOUT} images (seed {TEST_SEED})")
    total = 0
    for family in FAMILIES:
        print(family, *groups[family]["kept"])
        total += len(list(configurations(family)))
    print(f"{total} configurations x {REPEATS} seeds = {total * REPEATS} scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print the published seeds; no training dependencies")
    mode.add_argument("--check-inputs", action="store_true", help="Check catalog alignment and holdout without fitting")
    mode.add_argument("--rescreen", action="store_true", help="Repeat the ordered seed search before scoring each family")
    parser.add_argument("--features", type=Path, default=DATA / "features.h5")
    parser.add_argument("--images", type=Path, default=DATA / "Galaxy10_DECals_NoDuplicated.h5")
    parser.add_argument("--out", type=Path, default=Path("runs/galaxy10"), help="New or empty output directory")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for classifier training")
    args = parser.parse_args()
    if args.plan:
        plan()
        return
    if not args.check_inputs and args.out.exists() and (
            not args.out.is_dir() or any(args.out.iterdir())):
        parser.error(f"Choose a new or empty output directory: {args.out}")
    for path in (args.features, args.images):
        if not path.is_file():
            parser.error(f"Missing {path}. See docs/galaxy10-experiment-tutorial.md for the input files.")

    # Set the CPU mapper's thread count before importing the numerical libraries.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    sys.path.insert(0, str(ROOT))
    try:
        import torch
        from galaxy10.splits import load_catalogue, shared_test

        torch.set_num_threads(4)
        table, labels = load_catalogue(args.features, args.images)
        test = shared_test(labels)
        print(f"Verified {len(labels)} aligned images and embeddings; {len(test)} shared test images.")
        if args.check_inputs:
            return
        if not args.device.startswith("cuda:") or not torch.cuda.is_available():
            parser.error("Training requires CUDA; use --plan or --check-inputs for a non-training check.")
        torch.cuda.set_device(args.device)
        from galaxy10.experiment import run

        manifest = None if args.rescreen else read_manifest(MANIFEST)
        run(args.out, args.device, args.images, table, labels, test, manifest)
    except ImportError as exc:
        parser.error(f"{exc}. Install requirements-galaxy10.txt with compatible torch and torchvision builds.")


if __name__ == "__main__":
    main()
