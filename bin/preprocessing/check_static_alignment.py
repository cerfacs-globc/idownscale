"""Check that a static channel (elevation by default) is aligned with an aligned reference sample set.

Usage: python bin/preprocessing/check_static_alignment.py <sample_dir> --reference-dir <phase1_sample_dir> [--channel 0]
Samples are matched by file name. The channel is correlated with the reference as stored and flipped north-south.
Exit code 0 when the stored orientation matches the reference, 1 otherwise.
"""

import argparse
import json
import sys

sys.path.append(".")

from iriscc.validation_checks import check_static_alignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample_dir")
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--min-corr", type=float, default=0.9)
    args = parser.parse_args()
    result = check_static_alignment(args.sample_dir, args.reference_dir, channel=args.channel, n_samples=args.n_samples, min_corr=args.min_corr)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
