"""Compare the target ``y`` of each sample with the observation file, day by day, selected by date label.

Usage: python bin/preprocessing/check_target_vs_obs.py <sample_dir> --obs <obs.nc> --start 2003-01-01 --end 2024-12-31 [--var tas_min] [--offset 273.15]
``--offset`` is the expected constant ``y - obs`` (273.15 when samples are in kelvin and the observation file in degrees Celsius).
Exit code 0 when every day matches, 1 otherwise. Days without a finite target are listed but are not failures.
"""

import argparse
import sys

sys.path.append(".")

from iriscc.validation_checks import check_target_vs_obs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample_dir")
    parser.add_argument("--obs", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--var", default=None)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()
    result = check_target_vs_obs(args.sample_dir, args.obs, args.start, args.end, var=args.var, offset=args.offset, tol=args.tol)
    print(f"days requested: {result['n_days']} | missing sample files: {len(result['missing_samples'])}")
    print(f"observation time axis monotonic: {result['observation_time_monotonic']} | duplicate dates: {result['observation_duplicate_dates']}")
    print(f"offset y-obs: min {result['offset_min']} max {result['offset_max']} | largest spatial deviation: {result['max_spatial_deviation']:.5f}")
    print(f"days without a finite target: {result['no_finite_target']}")
    print(f"days where y differs from the observations: {len(result['mismatched'])}")
    for day, message in result["mismatched"][:20]:
        print(f"  {day}: {message}")
    print("OK" if result["ok"] else "FAILED")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
