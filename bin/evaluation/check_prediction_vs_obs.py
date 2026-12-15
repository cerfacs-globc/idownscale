"""Land-masked, cos(lat)-weighted difference of means of a prediction file against observations, with the orientation line.

Usage: python bin/evaluation/check_prediction_vs_obs.py --pred <prediction.nc> --obs <obs.nc> --mask-file <mask.nc> --start 2023-01-01 --end 2024-12-31
Prediction and observations are matched by date label and must share the same coordinates (both sorted ascending first);
otherwise the script stops. Prints the bias for all days, summer (JJA) and winter (DJF), and the time-mean correlation in the
identity, flipud and fliplr orientations: the identity must dominate. Exit code 0 when it does, 1 otherwise.
"""

import argparse
import sys

sys.path.append(".")

from iriscc.validation_checks import prediction_vs_obs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--obs", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--mask-file", default=None)
    parser.add_argument("--mask-var", default="mask")
    parser.add_argument("--pred-var", default=None)
    parser.add_argument("--obs-var", default=None)
    args = parser.parse_args()
    result = prediction_vs_obs(
        args.pred, args.obs, args.start, args.end, mask_file=args.mask_file, mask_var=args.mask_var, pred_var=args.pred_var, obs_var=args.obs_var
    )
    print(f"days: {result['n_days']} | land pixels: {result['land_pixels']} | degC converted: {result['converted_from_celsius']}")
    for key in ("all", "summer", "winter"):
        print(f"{key:7s} land, cos(lat)-weighted difference of means: {result['bias_' + key]:+.3f} K")
    corr = result["time_mean_correlation"]
    print(f"time-mean field correlation pred vs obs: identity {corr['identity']:.3f} | flipud {corr['flipud']:.3f} | fliplr {corr['fliplr']:.3f}")
    print("OK" if result["ok"] else "FAILED: the identity orientation does not dominate")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
