"""
Data correction, evaluation and saving of the bias corrected dataset using IBICUS python librairy

date : 16/07/2025
author : Zoé GARCIA
"""

import sys
sys.path.append(".")

import xarray as xr
import numpy as np
import argparse
import matplotlib.pyplot as plt
import pandas as pd
from ibicus.evaluate import marginal, metrics, trend
from ibicus.debias import CDFt

from bin.preprocessing.build_dataset_pp import build_perfect_model_target
from iriscc.datautils import (align_elevation_to_grid,
                              reformat_as_target,
                              return_unit,
                              Data)
from iriscc.plot_labels import value_range, year_span
from iriscc.variables import get_bc_diagnostics, get_ibicus_name
from iriscc.settings import (GRAPHS_DIR,
                             CONFIG,
                             get_bc_bundle_path,
                             get_bc_train_hist_dates,
                             get_bias_corrected_sample_dir,
                             get_bias_corrected_netcdf_path,
                             get_simu_family,
                             normalize_bc_tag,
                             get_simu_source,
                             get_source_output_label)


def apply_cdft_locationwise(
        debiaser: CDFt,
        obs: np.ndarray,
        cm_hist: np.ndarray,
        cm_future: np.ndarray,
        time_obs: np.ndarray,
        time_cm_hist: np.ndarray,
        time_cm_future: np.ndarray,
    ) -> np.ndarray:
    """
    Apply IBICUS CDFt one grid cell at a time.

    The upstream ``Debiaser.apply`` API is intended to do this internally, but
    with running-window mode enabled it currently validates the full 3D array
    sizes against the 1D time axes before location-wise dispatch. For our
    datasets that raises a false time-dimension mismatch. Dispatching through
    ``apply_location`` preserves the intended algorithm and matches the
    documented per-location definition.
    """
    output = np.empty_like(cm_future)
    for i, j in np.ndindex(obs.shape[1:]):
        output[:, i, j] = debiaser.apply_location(
            obs=obs[:, i, j],
            cm_hist=cm_hist[:, i, j],
            cm_future=cm_future[:, i, j],
            time_obs=time_obs,
            time_cm_hist=time_cm_hist,
            time_cm_future=time_cm_future,
        )
    return output


def corrected_geometry_reference(exp: str, simu: str, simu_source: str) -> str:
    if get_simu_family(exp, simu) == "rcm":
        return CONFIG[exp].get("gcm_source", "gcm_cnrm_cm6_1")
    return simu_source


def bundle_obs(bundle: dict) -> np.ndarray:
    if "obs" in bundle:
        return bundle["obs"]
    if "era5" in bundle:
        return bundle["era5"]
    raise KeyError("BC bundle does not contain an 'obs' or legacy 'era5' reference field.")


def build_corrected_dataset(reference_ds: xr.Dataset, var: str, values: np.ndarray, dates: np.ndarray) -> xr.Dataset:
    spatial_dims = reference_ds[var].dims
    coords = {"time": ("time", dates)}
    for coord_name in ("lon", "lat", "x", "y"):
        if coord_name not in reference_ds.coords:
            continue
        coord = reference_ds.coords[coord_name]
        if coord.dims:
            coords[coord_name] = (coord.dims, coord.values)
    return xr.Dataset(
        data_vars={var: (("time",) + spatial_dims, values)},
        coords=coords,
    )


def filter_dates(dates, startdate: str | None, enddate: str | None) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(dates)
    if startdate:
        dates = dates[dates >= pd.Timestamp(startdate)]
    if enddate:
        dates = dates[dates <= pd.Timestamp(enddate)]
    return dates


def target_sample_for_date(
    get_data: Data,
    exp: str,
    var: str,
    date,
    ssp: str,
    target_file,
    domain,
) -> np.ndarray:
    perfect_model_target_source = CONFIG[exp].get("perfect_model_target_source")
    if perfect_model_target_source:
        target_method = CONFIG[exp].get("perfect_model_target_method", "conservative_normed")
        y = build_perfect_model_target(
            get_data,
            perfect_model_target_source,
            var,
            date,
            ssp,
            target_file,
            domain,
            target_method,
        )
        return np.expand_dims(y, axis=0).astype(np.float32)

    ds_target = get_data.get_target_dataset(
        target=CONFIG[exp]["target"],
        var=var,
        date=date,
        source_name=CONFIG[exp].get("target_source"),
        skip_domain_crop=bool(CONFIG[exp].get("target_source_pregridded", False)),
    )
    try:
        return np.expand_dims(ds_target[var].values, axis=0).astype(np.float32)
    finally:
        ds_target.close()


def materialize_corrected_samples(
    *,
    corrected_ds: xr.Dataset,
    dates,
    dataset_bc_dir,
    orog: xr.DataArray,
    target_file,
    domain,
    get_data: Data,
    exp: str,
    var: str,
    ssp: str,
    include_target: bool,
    startdate: str | None = None,
    enddate: str | None = None,
    skip_existing: bool = False,
) -> None:
    for date in filter_dates(dates, startdate, enddate):
        date_str = date.date().strftime("%Y%m%d")
        sample_path = dataset_bc_dir / f"sample_{date_str}.npz"
        if skip_existing and sample_path.exists():
            print(f"{date} exists")
            continue
        print(date)
        ds_day = corrected_ds.sel(time=corrected_ds.time.dt.date == date.date()).isel(time=0, drop=True)
        ds_day_target = reformat_as_target(
            ds_day,
            target_file=target_file,
            domain=domain,
            method=CONFIG[exp].get("perfect_model_target_method", "conservative_normed"),
            mask=True,
            reuse_weights=True,
        )
        try:
            x = np.stack([align_elevation_to_grid(orog, ds_day_target), ds_day_target[var].values], axis=0).astype(np.float32)
        finally:
            ds_day_target.close()

        sample = {"x": x}
        if include_target:
            sample["y"] = target_sample_for_date(
                get_data=get_data,
                exp=exp,
                var=var,
                date=date,
                ssp=ssp,
                target_file=target_file,
                domain=domain,
            )

        np.savez(sample_path, **sample)


def plot_tprofiles_short_range(
        y: np.ndarray | None,
        x: np.ndarray,
        z: np.ndarray,
        title: str,
        savedir: str,
        var: str,
        simu: str | None = None
    ) -> None:
    """
    Plots the variable ``var`` for a short range of days and saves the plot to a file.

    Args:
        y (Optional[np.ndarray]): reference data (can be None).
        x (np.ndarray): data for simulations.
        z (np.ndarray): Bias-corrected data for simulations.
        title (str): Title of the plot.
        savedir (str): Path to save the generated plot.
        var (str): Variable name, used for the axis label and its unit.

    Returns
    -------
        None
    """
    plt.figure(figsize=(15, 5))
    if y is not None:
        plt.plot(y[1000:2000],label="ERA5", color="red")
    plt.plot(x[1000:2000],label=f"{simu}", color="blue")
    plt.plot(z[1000:2000],label=f"{simu} bc", color="green")
    plt.xlabel("Days")
    plt.ylabel(f"Daily {var} ({return_unit(var)})")
    plt.title(title)
    plt.legend()
    plt.savefig(savedir)

def plot_seasonal_hist(
        y: list | None,
        x: list,
        z: list,
        dates: list,
        title: str,
        savedir: str,
        var: str,
        simu: str | None = None
    ) -> None:
    """
    Plots seasonal histograms (winter and summer) for the variable ``var``.

    Args:
        y (list | None): Optional reference data for comparison (e.g., ERA5).
                            If None, only `x` and `z` are plotted.
        x (list): data for biased dataset.
        z (list): data for the corrected dataset.
        dates (list): List of dates corresponding to the data.
        title (str): Title for the plot.
        savedir (str): File path to save the generated plot.
        var (str): Variable name, used for the axis label and its unit.

    Returns
    -------
        None: The function saves the plot to the specified directory.
    """
    i_summer = []
    i_winter = []
    for index, date in enumerate(pd.DatetimeIndex(dates)):
        if date.month in [3,4,5,6,7,8]:
            i_summer.append(index)
        else:
            i_winter.append(index)
    _, (ax1, ax2) = plt.subplots(1,2, figsize=(8,4), sharey="row")
    if y is not None:
        ax1.hist([y[i] for i in i_winter], histtype="step", color="red", label="ERA5", density=True)
        ax2.hist([y[i] for i in i_summer], histtype="step", color="red", label="ERA5", density=True)
    ax1.hist([x[i] for i in i_winter], histtype="step", color="blue", label=f"{simu}", density=True)
    ax1.hist([z[i] for i in i_winter], histtype="step", color="green", label=f"{simu} bc", density=True)
    ax2.hist([x[i] for i in i_summer], histtype="step", color="blue", label=f"{simu}", density=True)
    ax2.hist([z[i] for i in i_summer], histtype="step", color="green", label=f"{simu} bc", density=True)
    plt.suptitle(title)
    ax1.set_title("Winter")
    ax2.set_title("Summer")
    unit = return_unit(var)
    ax1.set_xlabel(f"{var} ({unit})")
    ax2.set_xlabel(f"{var} ({unit})")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(savedir)

def monthly_mean(y: np.ndarray | None,
                 x: np.ndarray,
                 z: np.ndarray,
                 dates: list[str]
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the monthly mean of input arrays grouped by year and month.

    Args:
        y (Optional[np.ndarray]): An optional array of values. If None, it will be set to `x`.
        x (np.ndarray): An array of values to calculate the monthly mean for.
        z (np.ndarray): Another array of values to calculate the monthly mean for.
        dates (List[str]): A list of date strings corresponding to the input arrays.

    Returns
    -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    if y is None:
        y = x
    df = pd.DataFrame({"dates" : dates,
                                "y": y,
                                "x" : x,
                                "z" : z})
    df["month"] = pd.to_datetime(df["dates"]).dt.month
    df["year"] = pd.to_datetime(df["dates"]).dt.year
    df_month = df.groupby(["year","month"]).mean().reset_index()
    y_month = df_month["y"].values
    x_month = df_month["x"].values
    z_month = df_month["z"].values
    dates_month = df_month["dates"].values
    return y_month, x_month, z_month, dates_month


if __name__=="__main__":

    parser = argparse.ArgumentParser(description="Predict and plot results")
    parser.add_argument("--exp", type=str, help="Experiment name (e.g., exp1)")
    parser.add_argument("--ssp", type=str, help="SSP scenario (e.g., ssp585)")
    parser.add_argument("--simu", type=str, help="Simulation alias or model source key", default="gcm")
    parser.add_argument("--var", type=str, default=None,
                        help="Variable to bias-correct. Defaults to the experiment target variable (CONFIG[exp]['target_vars'][0]).")
    parser.add_argument("--test", action="store_true", help="Skip expensive diagnostics and only materialize corrected outputs")
    parser.add_argument("--bc-tag", type=str, default=None, help="Optional suffix to keep BC outputs separate across methods.")
    parser.add_argument("--startdate", type=str, default=None, help="Optional inclusive first date to materialize, formatted YYYYMMDD.")
    parser.add_argument("--enddate", type=str, default=None, help="Optional inclusive last date to materialize, formatted YYYYMMDD.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip corrected samples that already exist.")
    args = parser.parse_args()

    exp = args.exp
    ssp = args.ssp
    simu = args.simu
    var = args.var or CONFIG[exp]["target_vars"][0]
    ibicus_var = get_ibicus_name(var)
    metric_names, trend_type = get_bc_diagnostics(var)
    diagnostic_metrics = [getattr(metrics, name) for name in metric_names]
    bc_tag = normalize_bc_tag(args.bc_tag)
    domain =  CONFIG[exp]["domain"]
    bc_domain = CONFIG[exp].get("bc_domain", [-12.5, 27.5, 31., 71.])
    simu_source = get_simu_source(exp, simu)
    bc_reference_source = CONFIG[exp].get("bc_reanalysis_source", "era5")
    bc_reference_label = get_source_output_label(bc_reference_source)
    orog_file = CONFIG[exp]["orog_file"]
    target_file = CONFIG[exp]["target_file"]
    dataset = CONFIG[exp]["dataset"]
    dataset_bc_dir = get_bias_corrected_sample_dir(exp, simu, bc_tag)
    graphs_bias_dir = GRAPHS_DIR / "biascorrection"
    dataset_bc_dir.mkdir(parents=True, exist_ok=True)
    graphs_bias_dir.mkdir(parents=True, exist_ok=True)


    get_data_bc = Data(bc_domain)
    geometry_source = corrected_geometry_reference(exp, simu, simu_source)
    model_ds = get_data_bc.get_model_dataset(geometry_source, var, get_bc_train_hist_dates(exp)[0], ssp=ssp)
    get_data = Data(domain=domain)

    debiaser = CDFt.from_variable(variable=ibicus_var)

    train_hist = dict(np.load(get_bc_bundle_path(exp, simu, "train_hist"), allow_pickle=True))
    test_hist = dict(np.load(get_bc_bundle_path(exp, simu, "test_hist"), allow_pickle=True))
    test_future = dict(np.load(get_bc_bundle_path(exp, simu, "test_future"), allow_pickle=True))
    train_obs = bundle_obs(train_hist)
    test_obs = bundle_obs(test_hist)


    print("Applying IBICUS CDFt", flush=True)
    ##### 1980-1999
    train_hist_bc = apply_cdft_locationwise(
                                debiaser=debiaser,
                                obs=train_obs,
                                cm_hist=train_hist[simu],
                                cm_future=train_hist[simu],
                                time_obs=train_hist["dates"],
                                time_cm_hist=train_hist["dates"],
                                time_cm_future=train_hist["dates"])
    ##### 2000-2014
    test_hist_bc = apply_cdft_locationwise(
                                debiaser=debiaser,
                                obs=train_obs,
                                cm_hist=train_hist[simu],
                                cm_future=test_hist[simu],
                                time_obs=train_hist["dates"],
                                time_cm_hist=train_hist["dates"],
                                time_cm_future=test_hist["dates"])

    ##### 2015-2100
    test_future_bc = apply_cdft_locationwise(
                            debiaser=debiaser,
                            obs=train_obs,
                            cm_hist=train_hist[simu],
                            cm_future=test_future[simu],
                            time_obs=train_hist["dates"],
                            time_cm_hist=train_hist["dates"],
                            time_cm_future=test_future["dates"])
    if args.test:
        print("Skipping IBICUS diagnostics in --test mode", flush=True)
    else:
        var_marginal_bias_data = marginal.calculate_marginal_bias(metrics = diagnostic_metrics,
                                                                percentage_or_absolute="absolute",
                                                                obs = test_obs,
                                                                raw = test_hist[simu],
                                                                CDFt = test_hist_bc)
        plot = marginal.plot_marginal_bias(variable = ibicus_var,
                                           bias_df = var_marginal_bias_data)
        plot.savefig(GRAPHS_DIR /f"biascorrection/{var}_ibicus_bias_boxplot_{simu}.png")

        var_trend_bias_data = trend.calculate_future_trend_bias(statistics = ["mean", 0.05, 0.95],
                                                            trend_type = trend_type,
                                                            raw_validate = test_hist[simu], raw_future = test_future[simu],
                                                            metrics = diagnostic_metrics,
                                                            CDFt = [test_hist_bc, test_future_bc])

        plot = trend.plot_future_trend_bias_boxplot(variable = ibicus_var, bias_df = var_trend_bias_data,remove_outliers = True)
        plot.savefig(GRAPHS_DIR / f"biascorrection/{var}_ibicus_bias_futur_trend_{ssp}_{simu}.png")

        Y0 = np.mean(train_obs, axis=(1,2))
        X0 = np.mean(train_hist[simu], axis=(1,2))
        Z0 = np.mean(train_hist_bc, axis=(1,2))
        Y1 = np.mean(test_obs, axis=(1,2))
        X1 = np.mean(test_hist[simu], axis=(1,2))
        Z1 = np.mean(test_hist_bc, axis=(1,2))
        X2 = np.mean(test_future[simu], axis=(1,2))
        Z2 = np.mean(test_future_bc, axis=(1,2))

        print(Y0.shape, X0.shape, Z0.shape)
        print(Y1.shape, X1.shape, Z1.shape)
        print(X2.shape, Z2.shape)

        plot_tprofiles_short_range(Y0, X0, Z0,
                                   title = f"Daily {var} over the historical Train period ({year_span(train_hist['dates'])})",
                                   savedir=GRAPHS_DIR / f"biascorrection/{var}_ibicus_train_hist_tprofiles_{simu}.png",
                                   var=var,
                                   simu = simu)
        plot_tprofiles_short_range(Y1, X1, Z1,
                                   title = f"Daily {var} over the historical Test period ({year_span(test_hist['dates'])})",
                                   savedir=GRAPHS_DIR / f"biascorrection/{var}_ibicus_test_hist_tprofiles_{simu}.png",
                                   var=var,
                                   simu=simu)
        plot_tprofiles_short_range(None, X2, Z2,
                                   title = f"Daily {var} over the future Test period ({year_span(test_future['dates'])} {ssp})",
                                   savedir=GRAPHS_DIR / f"biascorrection/{var}_ibicus_test_future_tprofiles_{ssp}_{simu}.png",
                                   var=var,
                                   simu = simu)

        plt.figure(figsize=(6, 6))
        low, high = value_range(X1, Z1, X2, Z2)
        plt.scatter(X1, Z1, color="blue", s=5, label=year_span(test_hist["dates"]))
        plt.scatter(X2, Z2, color="green", s=5, label = f"{year_span(test_future['dates'])} {ssp}")
        plt.plot([low, high], [low, high], color="black")
        plt.xlim(low, high)
        plt.ylim(low, high)
        plt.legend()
        unit = return_unit(var)
        plt.xlabel(f"{var} {simu} ({unit})")
        plt.ylabel(f"{var} {simu} bc ({unit})")
        plt.title(f"Daily mean {var} over the historical and future test period")
        plt.savefig(GRAPHS_DIR /f"biascorrection/{var}_ibicus_test_hist_linear_{ssp}_{simu}.png")

        df_simu = pd.DataFrame({"dates" : np.concatenate((train_hist["dates"],
                                                 test_hist["dates"],
                                                 test_future["dates"]), axis=None),
                       "values" : np.concatenate((X0,
                                                  X1,
                                                  X2), axis=None),
                       "labels" : np.concatenate((np.ones_like(X0),
                                                  2*np.ones_like(X1),
                                                  3*np.ones_like(X2)), axis=None)})
        df_simu["year"] = pd.to_datetime(df_simu["dates"]).dt.year
        df_simu_year = df_simu.groupby("year").mean()

        df_obs = pd.DataFrame({"dates" : np.concatenate((train_hist["dates"],
                                                    test_hist["dates"]), axis=None),
                        "values" : np.concatenate((Y0,
                                                    Y1), axis=None),
                        "labels" : np.concatenate((np.ones_like(Y0),
                                                    2*np.ones_like(Y1)), axis=None)})
        df_obs["year"] = pd.to_datetime(df_obs["dates"]).dt.year
        df_obs_year = df_obs.groupby("year").mean()

        df_simu_bc = pd.DataFrame({"dates" : np.concatenate((train_hist["dates"],
                                                 test_hist["dates"],
                                                 test_future["dates"]), axis=None),
                       "values" : np.concatenate((Z0,
                                                  Z1,
                                                  Z2), axis=None),
                       "labels" : np.concatenate((np.ones_like(Z0),
                                                  2*np.ones_like(Z1),
                                                  3*np.ones_like(Z2)), axis=None)})
        df_simu_bc["year"] = pd.to_datetime(df_simu_bc["dates"]).dt.year
        df_simu_bc_year = df_simu_bc.groupby("year").mean()

        plt.figure(figsize=(8, 4))
        plt.plot(df_obs_year.index, np.where(df_obs_year["labels"]==1., df_obs_year["values"], None), color="red", label=bc_reference_label)
        plt.plot(df_simu_year.index, np.where(df_simu_year["labels"]==1., df_simu_year["values"], None), color="blue", label=simu)
        plt.plot(df_simu_bc_year.index, np.where(df_simu_bc_year["labels"]==1., df_simu_bc_year["values"], None), color="green", label=simu)
        plt.plot(df_obs_year.index, np.where(df_obs_year["labels"]==2., df_obs_year["values"], None), color="red")
        plt.plot(df_simu_year.index, np.where(df_simu_year["labels"]==2., df_simu_year["values"], None), color="blue")
        plt.plot(df_simu_bc_year.index, np.where(df_simu_bc_year["labels"]==2., df_simu_bc_year["values"], None), color="green")
        plt.plot(df_simu_year.index, np.where(df_simu_year["labels"]==3., df_simu_year["values"], None), color="blue")
        plt.plot(df_simu_bc_year.index, np.where(df_simu_bc_year["labels"]==3., df_simu_bc_year["values"], None), color="green")
        plt.title(f"Annual mean {var} {simu} ({ssp})")
        plt.ylabel(f"{var} ({return_unit(var)})")
        plt.legend()
        plt.savefig(GRAPHS_DIR/f"biascorrection/{var}_bc_datasets_temporal_profiles_ibicus_{ssp}_{simu}.png")

        Y0, X0, Z0, dates = monthly_mean(Y0, X0, Z0, train_hist["dates"])
        plot_seasonal_hist(Y0, X0, Z0, dates,
                           title =f"Monthly mean {var} over the historical Train period ({year_span(train_hist['dates'])})",
                           savedir=GRAPHS_DIR/f"biascorrection/{var}_ibicus_train_hist_histo_{simu}.png",
                           var=var,
                           simu=simu)
        Y1, X1, Z1, dates = monthly_mean(Y1, X1, Z1, test_hist["dates"])
        plot_seasonal_hist(Y1, X1, Z1, dates,
                           title =f"Monthly mean {var} over the historical Test period ({year_span(test_hist['dates'])})",
                           savedir=GRAPHS_DIR /f"biascorrection/{var}_ibicus_test_hist_histo_{simu}.png",
                            var=var,
                            simu=simu)
        _, X2, Z2, dates = monthly_mean(None, X2, Z2, test_future["dates"])
        plot_seasonal_hist(None, X2, Z2, dates,
                           title =f"Monthly mean {var} over the future Test period ({year_span(test_future['dates'])} {ssp})",
                           savedir=GRAPHS_DIR/f"biascorrection/{var}_ibicus_test_future_histo_{ssp}_{simu}.png",
                           var=var,
                           simu=simu)

    ds_train_hist_bc = build_corrected_dataset(model_ds, var, train_hist_bc, train_hist["dates"])
    ds_test_hist_bc = build_corrected_dataset(model_ds, var, test_hist_bc, test_hist["dates"])
    ds_test_future_bc = build_corrected_dataset(model_ds, var, test_future_bc, test_future["dates"])
    ds_train_hist_bc.to_netcdf(get_bias_corrected_netcdf_path(exp, simu, var, "train_hist", ssp=ssp, bc_tag=bc_tag))
    ds_test_hist_bc.to_netcdf(get_bias_corrected_netcdf_path(exp, simu, var, "test_hist", ssp=ssp, bc_tag=bc_tag))
    ds_test_future_bc.to_netcdf(get_bias_corrected_netcdf_path(exp, simu, var, "test_future", ssp=ssp, bc_tag=bc_tag))
    with xr.open_dataset(orog_file) as ds_orog:
        orog = ds_orog["elevation"].astype(np.float32).load()

    materialize_corrected_samples(
        corrected_ds=ds_train_hist_bc,
        dates=ds_train_hist_bc.time.values,
        dataset_bc_dir=dataset_bc_dir,
        orog=orog,
        target_file=target_file,
        domain=domain,
        get_data=get_data,
        exp=exp,
        var=var,
        ssp=ssp,
        include_target=True,
        startdate=args.startdate,
        enddate=args.enddate,
        skip_existing=args.skip_existing,
    )
    materialize_corrected_samples(
        corrected_ds=ds_test_hist_bc,
        dates=ds_test_hist_bc.time.values,
        dataset_bc_dir=dataset_bc_dir,
        orog=orog,
        target_file=target_file,
        domain=domain,
        get_data=get_data,
        exp=exp,
        var=var,
        ssp=ssp,
        include_target=True,
        startdate=args.startdate,
        enddate=args.enddate,
        skip_existing=args.skip_existing,
    )
    materialize_corrected_samples(
        corrected_ds=ds_test_future_bc,
        dates=ds_test_future_bc.time.values,
        dataset_bc_dir=dataset_bc_dir,
        orog=orog,
        target_file=target_file,
        domain=domain,
        get_data=get_data,
        exp=exp,
        var=var,
        ssp=ssp,
        include_target=False,
        startdate=args.startdate,
        enddate=args.enddate,
        skip_existing=args.skip_existing,
    )
    ds_train_hist_bc.close()
    ds_test_hist_bc.close()
    ds_test_future_bc.close()

