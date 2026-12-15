"""Fail if phase-1 predictor and target maps are not spatially aligned.

Usage: python bin/preprocessing/check_sample_alignment.py <sample_dir> [--x-channel 1] [--n-samples 60] [--target-dir <phase1_dir>]
Exit code 0 when aligned, 1 otherwise.
"""

import argparse
import json
import sys

sys.path.append(".")

from iriscc.sample_alignment import check_sample_alignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir")
    parser.add_argument("--x-channel", type=int, default=1)
    parser.add_argument("--target-dir", default=None, help="take y from this directory (for test samples without a target)")
    parser.add_argument("--n-samples", type=int, default=60)
    parser.add_argument("--min-corr", type=float, default=0.5)
    args = parser.parse_args()
    result = check_sample_alignment(
        args.sample_dir, x_channel=args.x_channel, target_dir=args.target_dir, n_samples=args.n_samples, min_corr=args.min_corr
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
