"""
Reformat RCM data to match target format for comparison.

date : 16/07/2025
author : Zoé GARCIA
"""

import argparse
import sys

import pandas as pd

sys.path.append('.')

from bin.training.predict_loop import get_target_format
from iriscc.datautils import Data, reformat_as_target
from iriscc.settings import CONFIG, RCM_RAW_DIR, DATES_BC_TEST_HIST
from iriscc.variables import get_unit


def _set_registry_units(dataset, var: str) -> None:
    """Record the canonical unit of the reformatted variable."""
    dataset[var].attrs["units"] = get_unit(var)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Reformat RCM to target for comparison ")
    parser.add_argument('--startdate', type=str, help='Start date (e.g., 20000101)', default=DATES_BC_TEST_HIST[0].strftime('%Y%m%d'))
    parser.add_argument('--enddate', type=str, help='End date (e.g., 20141231)', default=DATES_BC_TEST_HIST[-1].strftime('%Y%m%d'))
    parser.add_argument('--exp', type=str, help='Experiment name (e.g., exp1)')
    parser.add_argument('--var', type=str, help="Variable to reformat. Defaults to the experiment target variable.", default=None)
    args = parser.parse_args()
    exp = args.exp
    var = args.var or CONFIG[exp]['target_vars'][0]
    startdate = args.startdate
    enddate = args.enddate


    get_data = Data(domain=CONFIG[exp]['domain'])
    target = CONFIG[exp]['target']  
    
    dates = pd.date_range(start=startdate, end=enddate, freq='D')
    period = 'historical' if dates[-1] <= DATES_BC_TEST_HIST[-1] else CONFIG[exp]['ssp']
    ds_test_future, _ = get_target_format(exp, dates, var=var)
    for i, date in enumerate(dates):
        print(date)
        ds = get_data.get_rcm_dataset(var, date)
        ds = reformat_as_target(ds, 
                        target_file=CONFIG[exp]['target_file'], 
                        method='bilinear', 
                        domain=CONFIG[exp]['domain'], 
                        mask=True, 
                        crop_input=False,
                        crop_target=False, 
                        input_projection=None,
                        target_projection= CONFIG[exp]['pyproj_projection'],
                        reuse_weights=True)
        
        ds_test_future[var][i] = ds[var].values
    _set_registry_units(ds_test_future, var)
    ds_test_future.to_netcdf(RCM_RAW_DIR/f'ALADIN_reformat/{var}_EUR-12_CNRM-ESM2-1_{period}_r1i1p1f2_CNRM-MF_CNRM-ALADIN64E1_v1-r1_day_{startdate}-{enddate}_reformat_{target}.nc')

