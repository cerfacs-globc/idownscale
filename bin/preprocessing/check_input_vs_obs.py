"""Monthly bias and RMSE of one input year (for example an ERA5 yearly file) against the observations.

Usage: python bin/preprocessing/check_input_vs_obs.py --input tas_min_1d_2023_ERA5.nc --obs <obs.nc> --year 2023
The input is interpolated to the observation grid and compared on the observation land pixels. Months with an absolute bias
above ``--bias-limit`` or an RMSE above ``--rmse-limit`` are flagged: compare with the other years before concluding.
Exit code 0 when no month is flagged, 1 otherwise.
"""

import argparse
import sys

sys.path.append(".")

from iriscc.validation_checks import check_input_vs_obs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--obs", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--input-var", default=None)
    parser.add_argument("--obs-var", default=None)
    parser.add_argument("--bias-limit", type=float, default=2.5)
    parser.add_argument("--rmse-limit", type=float, default=3.5)
    args = parser.parse_args()
    result = check_input_vs_obs(
        args.input, args.obs, args.year, input_var=args.input_var, obs_var=args.obs_var, bias_limit=args.bias_limit, rmse_limit=args.rmse_limit
    )
    print(f"degC converted to K: {result['converted_from_celsius']}")
    print("month  days  input_mean_K  bias_K  rmse_K")
    for row in result["months"]:
        print(f"{row['month']:5d}  {row['n_days']:4d}  {row['input_mean']:12.2f}  {row['bias']:+6.2f}  {row['rmse']:6.2f}")
    print(f"flagged months: {result['flagged_months'] or 'none'}")
    print("OK" if result["ok"] else "FAILED")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
