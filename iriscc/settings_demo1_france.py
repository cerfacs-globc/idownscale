"""Settings of Demo 1: France, ``tas_min``, MPI-ESM1-2-HR, custom observations.

Load it with ``--settings-module iriscc.settings_demo1_france`` or
``IDOWNSCALE_SETTINGS_MODULE=iriscc.settings_demo1_france``.

It sits on top of the canonical settings and only adds what Demo 1 needs: the source
``gcm_mpi-esm1-2-hr``, the experiment ``exp_demo1_france`` and its dataset folder. No canonical
constant is rebound, so CNRM-CM6-1 experiments keep working under the same code.

File locations come from the environment, with the layout of the raw data as default:
``IDOWNSCALE_OBS_DEMO_DIR`` (folder of the Demo 1 observation files),
``IDOWNSCALE_CUSTOM_OBS_TARGET_GRID_FILE`` and ``IDOWNSCALE_CUSTOM_OBS_TARGET_TOPOGRAPHY_FILE``
(the same variables the custom-observation reader uses), ``IDOWNSCALE_GCM_BC_DIR``.
"""

from iriscc.settings_base import *  # noqa: F403  (re-exported by iriscc.settings)
from iriscc.settings_base import (
    CONFIG,
    DATASET_DIR,
    GCM_RAW_DIR,
    RAW_DIR,
    SOURCE_CATALOG,
    env_path,
    lambert_conformal,
    plate_carree,
)

OBS_DEMO_RAW_DIR = env_path("IDOWNSCALE_OBS_DEMO_DIR", RAW_DIR / "obs_demo1/MIN/France")
TARGET_CUSTOM_FILE = env_path(
    "IDOWNSCALE_CUSTOM_OBS_TARGET_GRID_FILE", OBS_DEMO_RAW_DIR / "tas_min_daily_2003_2024_france.nc"
)
OROG_CUSTOM_ETOPO_FILE = env_path(
    "IDOWNSCALE_CUSTOM_OBS_TARGET_TOPOGRAPHY_FILE", OBS_DEMO_RAW_DIR / "elevation_etopo_obs_demo1_france1.nc"
)
DATASET_EXP_DEMO_OBS_22Y_DIR_FRANCE = DATASET_DIR / "dataset_exp_demo1_22y_france"

SOURCE_CATALOG["gcm_mpi-esm1-2-hr"] = {
    "kind": "model",
    "root": GCM_RAW_DIR / "MPI-ESM1-2-HR",
    "geometry": "gcm",
    "data_type": "gcm",
    "output_label": "MPI-ESM1-2-HR",
    "member_id": "r1i1p1f1",
    "grid_label": "gn",
    "historical_pattern": "{var}*historical*r1i1p1f1*",
    "scenario_pattern": "{var}*{ssp}*",
    "orography_file": GCM_RAW_DIR / "MPI-ESM1-2-HR/orog_fx_MPI-ESM1-2-HR_historical_r1i1p1f1_gn.nc",
    "bias_corrected_root": env_path("IDOWNSCALE_GCM_BC_DIR", GCM_RAW_DIR / "MPI-ESM1-2-HR-BC"),
}

CONFIG["exp_demo1_france"] = {
    "target": "custom_obs",
    "domain": [-6.0, 10.0, 38.0, 54.0],
    "bc_domain": [-12.5, 27.5, 31.0, 71.0],
    "bias_correction_method": "ibicus_cdft",
    "phase1_reanalysis_source": "era5",
    "bc_reanalysis_source": "era5",
    "gcm_source": "gcm_mpi-esm1-2-hr",
    "rcm_source": "rcm_aladin",
    "target_source": "custom_obs",
    "training_frequency": "daily",
    "data_projection": plate_carree(),
    "fig_projection": lambert_conformal(central_latitude=51.0, central_longitude=7.5),
    "pyproj_projection": None,
    "shape": (64, 64),
    "target_file": TARGET_CUSTOM_FILE,
    "orog_file": OROG_CUSTOM_ETOPO_FILE,
    "dataset": DATASET_EXP_DEMO_OBS_22Y_DIR_FRANCE,
    "target_vars": ["tas_min"],
    "input_vars": ["elevation", "tas_min"],
    "channels": ["elevation", "tas_min input", "tas_min target"],
    "ssp": "ssp585",
    "model": "unet",
    "lapse_rate_correction": False,
    "fill_value": 0.0,
    "target_source_pregridded": False,
    "phase1_bridge_method": "conservative_normed",
    "phase1_target_method": "bilinear",
    "phase1_crop_target": True,
    "perfect_model_input_coarse_method": "conservative_normed",
    "perfect_model_input_target_method": "bilinear",
    "perfect_model_target_method": "bilinear",
    "phase1_start_date": "2003-01-01",
    "phase1_end_date": "2024-12-31",
    "train_split_dates": ["20030101", "20210101", "20230101"],
    "bc_train_hist_start_date": "2003-01-01",
    "bc_train_hist_end_date": "2018-12-31",
    "bc_test_hist_start_date": "2019-01-01",
    "bc_test_hist_end_date": "2024-12-31",
    "bc_test_future_start_date": "2025-01-01",
    "bc_test_future_end_date": "2100-12-31",
}
