import warnings
"""
Useful functions for data processing and reformatting.

date : 21/04/2026
author : Zoé GARCIA / Antigravity (v48)
"""

import xarray as xr
import numpy as np
import os
from pathlib import Path
import glob
import pandas as pd

from iriscc.variables import get_lapse_rate, get_unit, is_precipitation, is_temperature
from iriscc.settings import (TARGET_SAFRAN_FILE,
                             GCM_OROG_FILE,
                             COUNTRIES_MASK,
                             LANDSEAMASK_GCM,
                             LANDSEAMASK_ERA5,
                             LANDSEAMASK_EOBS,
                             SAFRAN_PROJ_PYPROJ,
                             CONFIG,
                             ERA5_OROG_FILE,
                             REGRID_WEIGHTS_DIR,
                             SOURCE_CATALOG)


def _axis_order(values: np.ndarray, axis: int) -> str:
   """Return 'a' if the coordinate increases along ``axis``, 'd' if it decreases."""
   values = np.asarray(values)
   if values.ndim == 1:
      first, last = values[0], values[-1]
   elif axis == 0:
      first, last = values[0, 0], values[-1, 0]
   else:
      first, last = values[0, 0], values[0, -1]
   return "a" if first <= last else "d"


def _grid_signature(ds: xr.Dataset) -> str:
   # The orientation (ascending/descending) is part of the signature: regridding weights are
   # index-based, so reusing a weights file built for a north-up grid on a south-up grid
   # (same size and same min/max) silently returns an upside-down field.
   lon = np.asarray(ds.lon.values)
   lat = np.asarray(ds.lat.values)
   return (
      f"{lon.shape[0]}x{lat.shape[0]}_"
      f"{float(np.nanmin(lon)):.6f}_{float(np.nanmax(lon)):.6f}_"
      f"{float(np.nanmin(lat)):.6f}_{float(np.nanmax(lat)):.6f}_"
      f"lat{_axis_order(lat, 0)}_lon{_axis_order(lon, 1)}"
   )



def align_elevation_to_grid(elevation: xr.DataArray, ds_grid: xr.Dataset | xr.DataArray, tol: float = 1e-3) -> np.ndarray:
   """Return ``elevation`` values on the exact latitude/longitude order of ``ds_grid``.

   Both are matched by coordinates, never by array position: an elevation file may store latitude
   descending while the grid it is stacked with is ascending. Raises ``ValueError`` when the two
   grids do not cover the same coordinates (a position-based stack would then be silently wrong).
   """
   if not isinstance(elevation, xr.DataArray):
      msg = (
         "align_elevation_to_grid needs an xarray DataArray carrying its latitude/longitude coordinates: "
         "a bare array would be matched by position, which is what this function exists to avoid"
      )
      raise TypeError(msg)
   lat_name = "lat" if "lat" in elevation.coords else "latitude"
   lon_name = "lon" if "lon" in elevation.coords else "longitude"
   target_lat = np.asarray(ds_grid["lat"].values)
   target_lon = np.asarray(ds_grid["lon"].values)
   if target_lat.ndim != 1 or target_lon.ndim != 1:
      msg = "align_elevation_to_grid needs 1-D latitude and longitude on the target grid"
      raise ValueError(msg)
   aligned = elevation.sel({lat_name: target_lat, lon_name: target_lon}, method="nearest", tolerance=tol)
   if aligned[lat_name].size != target_lat.size or aligned[lon_name].size != target_lon.size:
      msg = "elevation and target grid sizes differ"
      raise ValueError(msg)
   return aligned.transpose(lat_name, lon_name).values


def _require_unique_path(candidates: list[str], description: str) -> str:
   if not candidates:
      message = f"Missing {description}"
      raise FileNotFoundError(message)
   if len(candidates) > 1:
      joined = ", ".join(Path(candidate).name for candidate in candidates)
      message = f"Expected exactly one {description}, found {len(candidates)}: {joined}"
      raise FileExistsError(message)
   return candidates[0]

def mask_to_target_footprint(data, target_2d, name: str, source: str | None = None, target_label: str = "target"):
   """Set ``data`` to NaN where ``target_2d`` is NaN, after checking that both are on the same grid.

   A shape mismatch used to surface as a bare numpy broadcast error. It almost always means that two
   input files describe different grids (for example a target file and a topography file), so the
   message names both shapes and where ``data`` came from.
   """
   data = np.asarray(data)
   target_2d = np.asarray(target_2d)
   if data.shape != target_2d.shape:
      origin = f" (read from {source})" if source else ""
      message = (
         f"Grid mismatch while aligning {name} to the target footprint: {name} has shape {data.shape}{origin}, "
         f"{target_label} has shape {target_2d.shape}. Check that the observation files and the "
         f"topography/orography file describe the same grid and domain."
      )
      raise ValueError(message)
   return np.where(np.isnan(target_2d), np.nan, data)

def standardize_latlon_geometry(ds, add_xy_aliases: bool = False):
    # Generic regular lat/lon normalization for observation target grids.
    rename_dict = {}
    if "longitude" in ds.coords: rename_dict["longitude"] = "lon"
    if "latitude" in ds.coords: rename_dict["latitude"] = "lat"
    if rename_dict: ds = ds.rename(rename_dict)
    if "lat" in ds.coords and ds["lat"].ndim == 1 and ds.lat.values[0] > ds.lat.values[-1]:
        ds = ds.reindex(lat=ds.lat[::-1])

    if add_xy_aliases:
        if "lon" in ds.coords:
            ds = ds.assign_coords(x=ds.lon)
        if "lat" in ds.coords:
            ds = ds.assign_coords(y=ds.lat)
    return ds


def standardize_era5_geometry(ds):
    # v86.67 Native-First: Minimal Renaming for ESMF recognition
    return standardize_latlon_geometry(ds)


def standardize_gcm_geometry(ds):
    # v86.67 Native-First: Minimal Renaming for ESMF recognition
    return standardize_latlon_geometry(ds)


def standardize_eobs_geometry(ds):
    # v86.67 Post-Regrid Protocol: x/y Compatibility Bridge
    ds = standardize_latlon_geometry(ds, add_xy_aliases=True)
    return ds


def standardize_cerra_geometry(ds):
    if "latitude" in ds.coords:
        ds = ds.rename({"latitude": "lat"})
    if "longitude" in ds.data_vars:
        ds = ds.set_coords("longitude").rename({"longitude": "lon"})
    if "lon" in ds.coords:
        ds = standardize_longitudes(ds)
    return ds

def ARCHIVAL_standardize_dims_and_coords(ds) :
    # v48 DEPRECATED: Standardize via Named Plugins instead
    dim_mapping = {"x" : ["i", "ni", "xh", "nlon"],
                   "y" : ["j", "nj", "yh", "nlat"]}
    for standard_name, possible_names in dim_mapping.items() :
        for name in possible_names :
            if name in ds.dims :
                ds = ds.rename({name: standard_name})
                break
    return ds


def standardize_dims_and_coords(ds: xr.Dataset) -> xr.Dataset:
    """Compatibility wrapper for tests and generic geometry utilities."""
    rename_dict = {}
    if "nav_lon" in ds.coords:
        rename_dict["nav_lon"] = "lon"
    if "nav_lat" in ds.coords:
        rename_dict["nav_lat"] = "lat"
    if rename_dict:
        ds = ds.rename(rename_dict)

    ds = ARCHIVAL_standardize_dims_and_coords(ds)

    if "x" in ds.dims and "lon" not in ds.coords and "x" in ds.coords:
        ds = ds.assign_coords(lon=ds["x"])
    if "y" in ds.dims and "lat" not in ds.coords and "y" in ds.coords:
        ds = ds.assign_coords(lat=ds["y"])
    return ds



def standardize_longitudes(ds) :
    # v65faa6 Archival Sync: Mandatory -180..180 Shift and Monotonic Sort
    if "lon" in ds.coords:
        lon = np.asarray(ds.coords["lon"].values)
        ds = ds.assign_coords(
            lon=(ds.coords["lon"].dims, np.array(((lon + 180) % 360) - 180, copy=True))
        )
        if len(ds.lon.shape) == 1:
            ds = ds.sortby("lon")
    elif "x" in ds.coords :
        x = np.asarray(ds.x.values)
        ds = ds.assign_coords(
            x=(ds.coords["x"].dims, np.array((((x + 180) % 360) - 180), copy=True))
        )
        ds = ds.sortby("x")

    return ds


def generate_bounds(coord:np.ndarray) -> np.ndarray:
    bounds = np.zeros(len(coord) + 1)
    bounds[1:-1] = 0.5 * (coord[:-1] + coord[1:])
    bounds[0] = coord[0] - (coord[1] - coord[0]) / 2
    bounds[-1] = coord[-1] + (coord[-1] - coord[-2]) / 2
    # v48 Foundation: Maintain float64 for Grace Hopper stability
    return bounds.astype(np.float64)


def add_lon_lat_bounds(ds:xr.Dataset, projection=None, bounds_method="1") -> xr.Dataset:
   # v50 Strict Bounds Purge: Clear existing metadata to avoid alignment conflicts on ARM.
   # We drop both the variables and the dimensions to ensure a clean slate.
   existing_vars = [v for v in ["x_b", "y_b", "lon_b", "lat_b"] if v in ds.variables or v in ds.coords]
   if existing_vars:
       ds = ds.drop_vars(existing_vars, errors="ignore")

   if "x_b" in ds.dims: ds = ds.drop_dims("x_b")
   if "y_b" in ds.dims: ds = ds.drop_dims("y_b")

   if bounds_method == "1":
      if ds.lon.ndim == 1 and ds.lat.ndim == 1:
         x = ds.lon.values
         y = ds.lat.values
      elif projection is not None and "x" in ds.coords and "y" in ds.coords and ds.x.ndim == 1 and ds.y.ndim == 1:
         x = ds.x.values
         y = ds.y.values
      else:
         raise ValueError(
            "Cannot generate conservative bounds for this grid: expected 1D lon/lat "
            "or 1D x/y with a projection."
         )

      x_b = generate_bounds(x)
      y_b = generate_bounds(y)

      # float64 for ESMF compatibility on ARM
      x_b_2d, y_b_2d = np.meshgrid(x_b, y_b, indexing="xy")

      proj = projection

      if proj is not None:
         lon_b, lat_b = proj(x_b_2d, y_b_2d, inverse=True)
      else:
         lon_b, lat_b = x_b_2d, y_b_2d

      ds = ds.assign_coords(
         x_b=("x_b", x_b.astype(np.float64)),
         y_b=("y_b", y_b.astype(np.float64)),
         lon_b=(["y_b", "x_b"], lon_b.astype(np.float64)),
         lat_b=(["y_b", "x_b"], lat_b.astype(np.float64))
      )
   # (Method 2 omitted here as redundant for Era5/GCM regridding)
   return ds


def attach_native_cf_bounds(ds: xr.Dataset) -> xr.Dataset:
   """Expose native curvilinear bounds through CF metadata when available."""
   if "bounds_lon" not in ds.variables or "bounds_lat" not in ds.variables:
      return ds
   if "lon" not in ds.coords or "lat" not in ds.coords:
      return ds

   lon_bounds = ds["bounds_lon"]
   lat_bounds = ds["bounds_lat"]
   if "time" in lon_bounds.dims:
      lon_bounds = lon_bounds.isel(time=0, drop=True)
   if "time" in lat_bounds.dims:
      lat_bounds = lat_bounds.isel(time=0, drop=True)
   if "nvertex" not in lon_bounds.dims or "nvertex" not in lat_bounds.dims:
      return ds

   spatial_dims = tuple(dim for dim in lon_bounds.dims if dim != "nvertex")
   if len(spatial_dims) != 2:
      return ds

   ds = ds.copy()
   ds["lon_bounds"] = (("nvertex",) + spatial_dims, np.moveaxis(lon_bounds.values, -1, 0))
   ds["lat_bounds"] = (("nvertex",) + spatial_dims, np.moveaxis(lat_bounds.values, -1, 0))
   ds["lon"].attrs["bounds"] = "lon_bounds"
   ds["lat"].attrs["bounds"] = "lat_bounds"
   return ds


def _content_digest(*datasets) -> str:
   """Short hash of what the regridding weights depend on beyond the grid signature.

   Covers the mask, the full lon/lat (and bounds) arrays and every other coordinate without a
   time dimension, so a weights file is never reused for a different mask, bounds or coordinates.
   """
   import hashlib
   explicit = {"mask", "lon_b", "lat_b", "lon_bounds", "lat_bounds"}
   h = hashlib.sha1()
   for ds in datasets:
      if isinstance(ds, xr.DataArray):
         ds = ds.to_dataset(name=str(ds.name) if ds.name is not None else "data")
      names = sorted(
         n for n in ds.variables
         if "time" not in ds[n].dims and (n in explicit or n in ds.coords)
      )
      for name in names:
         arr = np.ascontiguousarray(np.asarray(ds[name].values))
         h.update(f"{name}|{arr.shape}|{arr.dtype}|".encode())
         h.update(repr(arr.tolist()).encode() if arr.dtype.kind == "O" else arr.tobytes())
   return h.hexdigest()[:16]


import threading
from collections import OrderedDict
_REGRIDDER_CACHE = OrderedDict()
_REGRIDDER_CACHE_LOCK = threading.Lock()
_REGRIDDER_CACHE_STATS = {"hit": 0, "miss": 0}


def _regridder_cache_size() -> int:
   """Max regridders kept in memory per process (IDOWNSCALE_REGRIDDER_CACHE_SIZE, default 2, 0 disables)."""
   return int(os.environ.get("IDOWNSCALE_REGRIDDER_CACHE_SIZE", "2"))


def _build_regridder(xe, ds_in, ds_out, method, w_file, reuse, **kwargs):
   """Process-local cache around _build_regridder_uncached.

   Keyed by the weights file name (grid signatures plus content digest incl. the mask), the method and
   the extra arguments. Only consulted when ``reuse`` is true, i.e. the weights file exists, so an
   explicit rebuild always rebuilds. Building a regridder from a weights file is expensive (xesmf adds
   NaNs to the weights of masked target grids on every construction), but the object is reusable.
   """
   size = _regridder_cache_size()
   key = (str(w_file), method, tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
   if reuse and size > 0:
      with _REGRIDDER_CACHE_LOCK:
         cached = _REGRIDDER_CACHE.get(key)
         if cached is not None:
            _REGRIDDER_CACHE.move_to_end(key)
            _REGRIDDER_CACHE_STATS["hit"] += 1
            return cached
   _REGRIDDER_CACHE_STATS["miss"] += 1
   regridder = _build_regridder_uncached(xe, ds_in, ds_out, method, w_file, reuse, **kwargs)
   if size > 0:
      with _REGRIDDER_CACHE_LOCK:
         _REGRIDDER_CACHE[key] = regridder
         _REGRIDDER_CACHE.move_to_end(key)
         while len(_REGRIDDER_CACHE) > size:
            _REGRIDDER_CACHE.popitem(last=False)
   return regridder


def _build_regridder_uncached(xe, ds_in, ds_out, method, w_file, reuse, **kwargs):
   """Read the weights file when ``reuse``; otherwise build the weights and write the file atomically.

   The weights go to a temporary file in the same folder, then ``os.replace`` moves it into place, so
   a parallel job never reads (or overwrites) a half-written weights file.
   """
   from pathlib import Path
   w_file = Path(w_file)
   if reuse:
      return xe.Regridder(ds_in, ds_out, method, reuse_weights=True, filename=str(w_file), **kwargs)
   import socket
   import time
   t_start = time.time()
   tmp_file = w_file.with_name(f"{w_file.stem}.{os.getpid()}.tmp.nc")
   try:
      regridder = xe.Regridder(ds_in, ds_out, method, reuse_weights=False, filename=str(tmp_file), **kwargs)
      os.replace(tmp_file, w_file)
   finally:
      if tmp_file.exists():
         tmp_file.unlink()
   print(f"[weights] built {w_file.name} pid={os.getpid()} host={socket.gethostname()} start={t_start:.3f} end={time.time():.3f}", flush=True)
   regridder.filename = str(w_file)
   return regridder


def _weights_path(prefix, ds_in, ds_out):
   """Weights file inside REGRID_WEIGHTS_DIR, keyed by the grids and by the content digest."""
   return REGRID_WEIGHTS_DIR / (
      f"{prefix}_{_grid_signature(ds_in)}_to_{_grid_signature(ds_out)}_{_content_digest(ds_in, ds_out)}.nc"
   )


def interpolation_target_grid(ds:xr.Dataset,
                              ds_target:xr.Dataset,
                              method:str,
                              input_projection=None,
                              target_projection=None,
                              bounds_method="1",
                              reuse_weights:bool=False) -> xr.Dataset:
   import xesmf as xe
   for var in ds.data_vars:
         data = ds[var].values
         if data.ndim == 2 or data.ndim == 3:
            ds[var].values = np.asfortranarray(data)
            ds[var].values = np.ascontiguousarray(data)
   if method != "bilinear":
      ds = attach_native_cf_bounds(ds)
      ds_target = attach_native_cf_bounds(ds_target)
      # v49 Cornerstone Resolution: Force regeneration of bounds to ensure ESMF alignment.
      if "lon" in ds.coords and "lon_b" not in ds and "lon_bounds" not in ds.variables:
         ds = add_lon_lat_bounds(ds, input_projection, bounds_method)
      if "lon" in ds_target.coords and "lon_b" not in ds_target and "lon_bounds" not in ds_target.variables:
         ds_target = add_lon_lat_bounds(ds_target, target_projection, bounds_method)
   w_file = REGRID_WEIGHTS_DIR / (
      f"weights_{method}_{_grid_signature(ds)}_to_{_grid_signature(ds_target)}_{_content_digest(ds, ds_target)}.nc"
   )
   reuse = reuse_weights and os.path.exists(w_file)
   if method == "bilinear":
      regridder = _build_regridder(xe, ds, ds_target, method, w_file, reuse, extrap_method="nearest_s2d")
   else:
      regridder = _build_regridder(xe, ds, ds_target, method, w_file, reuse)
   ds_out = regridder(ds)
   return ds_out


def mask_reference_variable(ds_target: xr.Dataset, mask_var: str | None = None) -> str:
    """Name of the variable whose NaN footprint defines the target mask.

    ``mask_var`` wins when given. Otherwise the target must carry exactly one gridded data
    variable; with several, the caller has to say which one (no variable name is assumed).
    """
    if mask_var is not None:
        if mask_var not in ds_target.data_vars:
            msg = f"mask_var {mask_var!r} is not in the target (variables: {list(ds_target.data_vars)})"
            raise ValueError(msg)
        return mask_var
    candidates = [name for name, da in ds_target.data_vars.items() if name != "mask" and da.ndim >= 2]
    if len(candidates) != 1:
        msg = f"cannot infer the mask variable from {candidates}; pass mask_var"
        raise ValueError(msg)
    return candidates[0]


def reformat_as_target(ds:xr.Dataset,
                       target_file,
                       method:str,
                       domain:tuple,
                       mask:bool=False,
                       crop_input:bool=False,
                       crop_target:bool=False,
                       input_projection=None,
                       target_projection=None,
                       reuse_weights:bool=False,
                       mask_var: str | None = None) -> xr.Dataset:
    if isinstance(target_file, (str, Path)):
       ds_target = xr.open_dataset(str(target_file), engine="netcdf4")
    else:
       ds_target = target_file

    if "time" in ds_target.dims:
       ds_target = ds_target.isel(time=0, drop=True)

    # Standardize the target according to its actual grid structure.
    target_hint = str(target_file).lower() if isinstance(target_file, (str, Path)) else ""
    if "safran" in target_hint:
       ds_target = ARCHIVAL_standardize_dims_and_coords(ds_target)
    elif ("lon" in ds_target.coords and "lat" in ds_target.coords
          and ds_target.lon.ndim == 2 and ds_target.lat.ndim == 2):
       ds_target = standardize_cerra_geometry(ds_target)
    else:
       ds_target = standardize_eobs_geometry(ds_target)

    ds_target = standardize_longitudes(ds_target)

    if crop_input:
       ds = crop_domain_from_ds(ds, domain)
    if crop_target:
       ds_target = crop_domain_from_ds(ds_target, domain)

    if mask :
       if "mask" not in list(ds_target.keys()):
          ds_target["mask"] = xr.where(~np.isnan(ds_target[mask_reference_variable(ds_target, mask_var)]), 1, 0)

    ds = interpolation_target_grid(ds,
                                   ds_target,
                                   method,
                                   input_projection,
                                   target_projection,
                                   reuse_weights=reuse_weights)
    return ds


def crop_domain_from_ds(ds:xr.Dataset, domain:tuple) -> xr.Dataset:
   # v47 Direct Coordinate Selection: Immunity to dimension-index ambiguity.
   if domain:
      if "lon" in ds.coords:
         mask_lon = (ds.lon >= domain[0]) & (ds.lon <= domain[1])
         mask_lat = (ds.lat >= domain[2]) & (ds.lat <= domain[3])
         domain_mask = mask_lon & mask_lat
         # Map coordinate masks to correct dimension handles (x/y)
         dim_x = "x" if "x" in ds.dims else "lon"
         dim_y = "y" if "y" in ds.dims else "lat"
         if getattr(mask_lon, "ndim", 1) == 2:
            mask_lon = np.any(mask_lon, axis=0)
         if getattr(mask_lat, "ndim", 1) == 2:
            mask_lat = np.any(mask_lat, axis=1)
         ds = ds.isel({dim_x: mask_lon, dim_y: mask_lat})
         if getattr(domain_mask, "ndim", 1) == 2:
            domain_mask = domain_mask.isel({dim_x: mask_lon, dim_y: mask_lat})
            for var in ds.data_vars:
               if ds[var].dims[-2:] == (dim_y, dim_x):
                  ds[var] = ds[var].where(domain_mask)
      else:
         ds = ds.sel(lon=slice(domain[0], domain[1]), lat=slice(domain[2], domain[3]))
   return ds


def remove_countries(array:np.ndarray) -> np.ndarray:
   ds = xr.open_dataset(COUNTRIES_MASK, engine="netcdf4")
   ds = standardize_eobs_geometry(ds)
   # v48 Unambiguous Sync: Reindex dimension y using coordinate lat
   ds = ds.reindex(y=ds.lat.values[::-1])
   ds = crop_domain_from_ds(ds, CONFIG["exp3"]["domain"])
   ds = ds.drop_vars("spatial_ref")
   index = ds["index"].values
   countries_to_remove = [41.0, 56.0, 105.0, 112.0, 28.0]
   mask = np.isin(index, countries_to_remove)
   index = np.where(mask, index, np.nan)
   ds["index"].values = index
   ds["mask"] = xr.where(~np.isnan(ds["index"]), 1, 0)
   ds_saf = xr.open_dataset(TARGET_SAFRAN_FILE, engine="netcdf4").isel(time=0)
   ds_saf = ARCHIVAL_standardize_dims_and_coords(ds_saf)
   ds_saf["mask"] = xr.where(~np.isnan(ds_saf[mask_reference_variable(ds_saf)]), 1, 0)
   ds = interpolation_target_grid(ds, ds_saf, method="conservative_normed", target_projection=SAFRAN_PROJ_PYPROJ)
   index = ds["index"].values
   index = xr.where(~np.isnan(index), 1, 0)
   array[index == 1] = np.nan
   return array


def _standardize_geometry_by_name(ds: xr.Dataset, geometry: str) -> xr.Dataset:
   if geometry == "era5":
      # standardize_era5_geometry already returns ascending latitude (South-at-Top).
      # A second reversal here (left over from before standardize_latlon_geometry
      # reordered latitude) would hand a descending ERA5 to regridding weights built
      # for an ascending source and silently flip the predictor.
      ds = standardize_era5_geometry(ds)
      ds = standardize_longitudes(ds)
      return ds
   if geometry == "gcm":
      ds = standardize_gcm_geometry(ds)
      ds = standardize_longitudes(ds)
      return ds
   if geometry == "eobs":
      return standardize_eobs_geometry(ds)
   if geometry in {"latlon", "regular_latlon", "external_target_grid"}:
      ds = standardize_latlon_geometry(ds, add_xy_aliases=True)
      return standardize_longitudes(ds)
   if geometry == "cerra":
      return standardize_cerra_geometry(ds)
   if geometry == "safran":
      return ds
   if geometry == "rcm":
      if "x" in ds.dims and "x" not in ds.coords:
         ds = ds.assign_coords(x=("x", np.arange(ds.sizes["x"], dtype=np.float64) * 1000.0))
      if "y" in ds.dims and "y" not in ds.coords:
         ds = ds.assign_coords(y=("y", np.arange(ds.sizes["y"], dtype=np.float64) * 1000.0))
      return ds
   return ds


def _mask_rule(rule: str):
   if rule == "drop_lt_2":
      return lambda data: data < 2
   if rule == "drop_lt_0.1":
      return lambda data: data < 0.1
   if rule == "drop_eq_1":
      return lambda data: data == 1.0
   if rule == "drop_eq_0":
      return lambda data: data == 0.0
   raise ValueError(
      "Invalid mask rule. Choose from 'drop_lt_2', 'drop_lt_0.1', 'drop_eq_1', or 'drop_eq_0'."
   )


def _resolve_mask_definition(mask_type: str, source_spec: dict | None = None) -> tuple[Path | str, str, str, str]:
   if mask_type == "gcm":
      return LANDSEAMASK_GCM, "gcm", "sftlf", "drop_lt_2"
   if mask_type == "era5":
      return LANDSEAMASK_ERA5, "era5", "lsm", "drop_lt_0.1"
   if mask_type == "eobs":
      return LANDSEAMASK_EOBS, "eobs", "landseamask", "drop_eq_1"
   if source_spec and source_spec.get("mask_file"):
      return (
         source_spec["mask_file"],
         source_spec.get("mask_geometry", source_spec.get("geometry", "regular_latlon")),
         source_spec.get("mask_var", "landseamask"),
         source_spec.get("mask_rule", "drop_eq_0"),
      )
   raise ValueError("Invalid mask_type. Choose from 'gcm', 'era5', 'eobs', or configure a custom mask_file.")


def apply_landseamask(ds:xr.Dataset, mask_type:str, variables, domain=None, source_spec: dict | None = None) -> xr.Dataset:
   mask_file, mask_geometry, mask_var_name, mask_rule = _resolve_mask_definition(mask_type, source_spec)
   mask = xr.open_dataset(mask_file, engine="netcdf4")
   if "time" in mask.dims:
      mask = mask.isel(time=0)
   mask = _standardize_geometry_by_name(mask, mask_geometry)
   mask_var = mask[mask_var_name]

   mask = mask.sel(
      lon=slice(ds["lon"].values.min(), ds["lon"].values.max()),
      lat=slice(ds["lat"].values.min(), ds["lat"].values.max()),
   )
   condition = _mask_rule(mask_rule)(mask_var.sel(lon=mask["lon"], lat=mask["lat"]))
   for var in variables:
      ds[var] = ds[var].where(~condition)
      ds["mask"] = xr.where(~np.isnan(ds[var]), 1, 0)
   return ds


class Data:
   def __init__(self, domain=None, gcm_source: str | None = None):
      self.domain = domain
      self.gcm_source = gcm_source

   def get_source_spec(self, source_name: str) -> dict:
      if source_name not in SOURCE_CATALOG:
         raise KeyError(f"Unknown source '{source_name}'. Add it to SOURCE_CATALOG in iriscc/settings.py.")
      return SOURCE_CATALOG[source_name]

   def _standardize_source_geometry(self, ds: xr.Dataset, geometry: str) -> xr.Dataset:
      return _standardize_geometry_by_name(ds, geometry)

   def _resolve_source_files(self, source_name: str, var: str, date=None, ssp: str | None = None) -> list[str]:
      spec = self.get_source_spec(source_name)
      root = Path(spec["root"])
      candidates: list[str] = []

      if "yearly_patterns" in spec:
         if date is None:
            raise ValueError(f"Source '{source_name}' requires a date for yearly file lookup.")
         for pattern in spec["yearly_patterns"]:
            candidates.extend(glob.glob(str(root / pattern.format(var=var, year=date.year, ssp=ssp or ""))))
      elif "yearly_pattern" in spec:
         if date is None:
            raise ValueError(f"Source '{source_name}' requires a date for yearly file lookup.")
         candidates.extend(glob.glob(str(root / spec["yearly_pattern"].format(var=var, year=date.year, ssp=ssp or ""))))
      elif date is None or date < pd.Timestamp("2015-01-01"):
         pattern = spec.get("historical_pattern") or spec.get("scenario_pattern") or spec.get("glob_pattern")
         if pattern is not None:
            candidates.extend(glob.glob(str(root / pattern.format(var=var, ssp=ssp or ""))))
      else:
         pattern = spec.get("scenario_pattern") or spec.get("historical_pattern") or spec.get("glob_pattern")
         if pattern is not None:
            candidates.extend(glob.glob(str(root / pattern.format(var=var, ssp=ssp or ""))))

      if not candidates:
         raise FileNotFoundError(f"Missing source file for source='{source_name}', var='{var}', date='{date}', ssp='{ssp}'")
      return list(np.sort(np.array(candidates)))

   def _resolve_source_file(self, source_name: str, var: str, date=None, ssp: str | None = None) -> str:
      spec = self.get_source_spec(source_name)
      candidates = self._resolve_source_files(source_name, var, date=date, ssp=ssp)
      if date is not None and spec.get("geometry") == "rcm":
         for candidate in candidates:
            tail = Path(candidate).name.split("_")[-1]
            if len(tail) >= 17 and tail[:8].isdigit() and tail[9:17].isdigit():
               start_year = int(tail[:4])
               end_year = int(tail[9:13])
               if start_year <= date.year <= end_year:
                  return candidate
      if self.domain == [-6.0, 10.0, 38.0, 54.0] and source_name == "eobs" and len(candidates) > 1:
         france_candidates = [candidate for candidate in candidates if "_france" in Path(candidate).name]
         if len(france_candidates) == 1:
            return france_candidates[0]
      return _require_unique_path(
         candidates,
         f"source file for source='{source_name}', var='{var}', date='{date}', ssp='{ssp}'",
      )

   def _open_source_dataset(self, source_name: str, var: str, date=None, ssp: str | None = None) -> xr.Dataset:
      spec = self.get_source_spec(source_name)
      if spec.get("combine_files_by") == "time":
         files = self._resolve_source_files(source_name, var, date=date, ssp=ssp)
         datasets = []
         for file in files:
            ds_i = xr.open_dataset(file, engine="netcdf4")
            ds_i = self._standardize_source_geometry(ds_i, spec.get("geometry", "none"))
            if date is not None and "time" in ds_i.dims:
               mask = (
                  (ds_i.time.dt.year == date.year)
                  & (ds_i.time.dt.month == date.month)
                  & (ds_i.time.dt.day == date.day)
               )
               if int(mask.sum()) == 0:
                  ds_i.close()
                  continue
               ds_i = ds_i.isel(time=mask)
            datasets.append(ds_i)
         if not datasets:
            raise FileNotFoundError(
               f"Missing matching time slices for source='{source_name}', var='{var}', date='{date}', ssp='{ssp}'"
            )
         ds = xr.concat(datasets, dim="time").sortby("time")
         return ds
      file = self._resolve_source_file(source_name, var, date=date, ssp=ssp)
      ds = xr.open_dataset(file, engine="netcdf4")
      ds = self._standardize_source_geometry(ds, spec.get("geometry", "none"))
      return ds

   def clean_data(self, data, var, data_type=None, units=None):
      """Put data in registry units (K, mm/day), using the declared `units` when known.

      Unknown or missing units fall back to the former heuristics, with a warning.
      """
      u = (units or "").strip().lower().replace(" ", "")
      if is_precipitation(var):
         data[data < 0] = 0.
         if u:
            per_second = any(t in u for t in ("s-1", "s^-1", "/s", "persecond"))
            per_day = any(t in u for t in ("day", "d-1", "d^-1", "/d"))
            if per_second:
               data = data * 3600 * 24
            elif not per_day:
               warnings.warn(f"{var}: unrecognised units '{units}', falling back on data_type '{data_type}'")
               if data_type in ("gcm", "rcm"):
                  data = data * 3600 * 24
         else:
            warnings.warn(f"{var}: no units attribute, falling back on data_type '{data_type}'")
            if data_type in ("gcm", "rcm"):
               data = data * 3600 * 24
      if is_temperature(var):
         if u in ("k", "kelvin"):
            pass
         elif u in ("c", "degc", "degreec", "degrees_c", "celsius", "degree_celsius", "degrees_celsius"):
            data = data + 273.15
         else:
            warnings.warn(f"{var}: units '{units}' not recognised, guessing K/degC from the mean")
            if np.nanmean(data) < 100:
               data = data + 273.15
      return data

   def get_era5_dataset(self, var:str, date, lapse_rate_correction:bool=False, orog_target_file:str=None, reuse_weights:bool=False):
      return self.get_reanalysis_dataset(
         "era5",
         var,
         date,
         lapse_rate_correction=lapse_rate_correction,
         orog_target_file=orog_target_file,
         reuse_weights=reuse_weights,
      )

   def get_reanalysis_dataset(
      self,
      source_name: str,
      var: str,
      date,
      lapse_rate_correction: bool = False,
      orog_target_file: str = None,
      reuse_weights: bool = False,
   ):
      import xesmf as xe
      spec = self.get_source_spec(source_name)
      ds = self._open_source_dataset(source_name, var, date=date)

      if lapse_rate_correction and get_lapse_rate(var) is not None and orog_target_file:
          # Native-First Induction: Regrid Raw Orog to Target before Standardizing
          source_orog_file = spec.get("orography_file", ERA5_OROG_FILE)
          ds_z = xr.open_dataset(source_orog_file, engine="netcdf4").isel(time=0)
          # Minimal Input Sync
          if "longitude" in ds_z.coords: ds_z = ds_z.rename({"longitude":"lon", "latitude":"lat"})
          ds_z = standardize_longitudes(ds_z)
          h_source = (ds_z["z"] / 9.80665).fillna(0)
          ds_target_orog = xr.open_dataset(orog_target_file, engine="netcdf4")
          if "time" in ds_target_orog.dims: ds_target_orog = ds_target_orog.isel(time=0)
          h_target = (ds_target_orog["elevation"] if "elevation" in ds_target_orog else ds_target_orog["z"]).fillna(0)
          if "z" in ds_target_orog: h_target = h_target / 9.80665

          w_file_to_era5 = _weights_path(f"weights_target_to_era5_{self.domain[0]}", h_target, ds)
          reuse_to_era5 = reuse_weights and os.path.exists(w_file_to_era5)
          regridder_to_era5 = _build_regridder(xe, h_target, ds, "bilinear", w_file_to_era5, reuse_to_era5)
          h_target_coarse = regridder_to_era5(h_target)
          w_file_z_to_era5 = _weights_path(f"weights_source_z_to_era5_{self.domain[0]}", h_source, ds)
          reuse_z_to_era5 = reuse_weights and os.path.exists(w_file_z_to_era5)
          regridder_z_to_era5 = _build_regridder(xe, h_source, ds, "bilinear", w_file_z_to_era5, reuse_z_to_era5)
          h_source_coarse = regridder_z_to_era5(h_source)

          # RAW Inductive Subtraction (No alias noise)
          delta_h = h_target_coarse - h_source_coarse

          # Post-Subtraction Standardization
          ds = standardize_eobs_geometry(ds)
          delta_h = standardize_eobs_geometry(delta_h)

          ds[var].values = ds[var].values + (delta_h.values * (-get_lapse_rate(var)))

      # v48 Reference: Crop AFTER correction
      ds = self.crop_time_dim(ds, date)
      ds = crop_domain_from_ds(ds, self.domain)
      ds[var].values = self.clean_data(ds[var].values, var, units=ds[var].attrs.get("units"), data_type=spec.get("data_type", "era5"))
      return ds

   def get_gcm_dataset(self, var:str, date, ssp:str=None, lapse_rate_correction:bool=False, orog_target_file:str=None,
                       reuse_weights:bool=False, source_name: str | None = None):
      source_name = source_name or self.gcm_source
      if not source_name:
         msg = "no GCM source: pass source_name or build Data(gcm_source=...) from the experiment's gcm_source setting"
         raise ValueError(msg)
      return self.get_model_dataset(
         source_name,
         var,
         date,
         ssp=ssp,
         lapse_rate_correction=lapse_rate_correction,
         orog_target_file=orog_target_file,
         reuse_weights=reuse_weights,
      )

   def get_model_dataset(
      self,
      source_name: str,
      var: str,
      date,
      ssp: str = None,
      lapse_rate_correction: bool = False,
      orog_target_file: str = None,
      reuse_weights: bool = False,
   ):
      import xesmf as xe
      spec = self.get_source_spec(source_name)
      if spec.get("geometry") == "rcm":
         return self.get_rcm_dataset_from_source(
            source_name,
            var,
            date,
            ssp=ssp,
            lapse_rate_correction=lapse_rate_correction,
            orog_target_file=orog_target_file,
         )
      ds = self._open_source_dataset(source_name, var, date=date, ssp=ssp)

      if lapse_rate_correction and get_lapse_rate(var) is not None and orog_target_file:
          source_orog_file = spec.get("orography_file", GCM_OROG_FILE)
          ds_z = xr.open_dataset(source_orog_file, engine="netcdf4")
          if "time" in ds_z.dims: ds_z = ds_z.isel(time=0)
          # Minimal Input Sync
          if "longitude" in ds_z.coords: ds_z = ds_z.rename({"longitude":"lon", "latitude":"lat"})
          ds_z = standardize_longitudes(ds_z)
          h_source = ds_z["orog"].fillna(0)

          ds_target_orog = xr.open_dataset(orog_target_file, engine="netcdf4")
          if "time" in ds_target_orog.dims: ds_target_orog = ds_target_orog.isel(time=0)
          h_target = (ds_target_orog["elevation"] if "elevation" in ds_target_orog else ds_target_orog["z"]).fillna(0)
          if "z" in ds_target_orog: h_target = h_target / 9.80665

          w_file_to_gcm = _weights_path(f"weights_target_to_gcm_{self.domain[0]}", h_target, ds)
          reuse_to_gcm = reuse_weights and os.path.exists(w_file_to_gcm)
          regridder_to_gcm = _build_regridder(xe, h_target, ds, "bilinear", w_file_to_gcm, reuse_to_gcm)
          h_target_coarse = regridder_to_gcm(h_target)
          w_file_z_to_gcm = _weights_path(f"weights_source_z_to_gcm_{self.domain[0]}", h_source, ds)
          reuse_z_to_gcm = reuse_weights and os.path.exists(w_file_z_to_gcm)
          regridder_z_to_gcm = _build_regridder(xe, h_source, ds, "bilinear", w_file_z_to_gcm, reuse_z_to_gcm)
          h_source_coarse = regridder_z_to_gcm(h_source)

          # RAW Inductive Subtraction (No alias noise)
          delta_h = h_target_coarse - h_source_coarse

          # Post-Subtraction Standardization
          ds = standardize_eobs_geometry(ds)
          delta_h = standardize_eobs_geometry(delta_h)

          ds[var].values = ds[var].values + (delta_h.values * (-get_lapse_rate(var)))

      # v48 Reference: Crop AFTER correction
      ds = self.crop_time_dim(ds, date)
      ds = crop_domain_from_ds(ds, self.domain)
      ds[var].values = self.clean_data(ds[var].values, var, units=ds[var].attrs.get("units"), data_type=spec.get("data_type", "gcm"))
      return ds


   def get_rcm_dataset(self, var:str, date, ssp:str=None, lapse_rate_correction:bool=False, orog_target_file:str=None):
      return self.get_rcm_dataset_from_source("rcm_aladin", var, date, ssp=ssp, lapse_rate_correction=lapse_rate_correction, orog_target_file=orog_target_file)

   def get_rcm_dataset_from_source(self, source_name: str, var: str, date, ssp: str = None, lapse_rate_correction: bool = False, orog_target_file: str = None):
      spec = self.get_source_spec(source_name)
      root = Path(spec["root"])
      if not root.exists():
         raise FileNotFoundError(
            f"Missing root directory for model source '{source_name}': {root}. "
            f"Set the corresponding source override env var or populate the raw-data layout."
         )

      def resolve_matches(*pattern_keys: str) -> list[str]:
         matches: list[str] = []
         for key in pattern_keys:
            pattern = spec.get(key)
            if pattern is None:
               continue
            matches.extend(glob.glob(str(root / pattern.format(var=var, ssp=ssp or "ssp585"))))
         return list(np.sort(np.array(matches))) if matches else []

      def require_matches(context: str, *pattern_keys: str) -> list[str]:
         matches = resolve_matches(*pattern_keys)
         if not matches:
            requested = [key for key in pattern_keys if spec.get(key) is not None]
            raise FileNotFoundError(
               f"Missing RCM source files for source='{source_name}', var='{var}', date='{date}', "
               f"ssp='{ssp}', root='{root}', searched_patterns={requested}"
            )
         return matches

      def require_single_match(context: str, *pattern_keys: str) -> str:
         return _require_unique_path(
            require_matches(context, *pattern_keys),
            (
               f"RCM source file for source='{source_name}', var='{var}', date='{date}', "
               f"ssp='{ssp}', root='{root}', context='{context}'"
            ),
         )

      if date is None:
         file = require_single_match("date=None", "scenario_pattern", "historical_pattern")
         ds = xr.open_dataset(file).isel(time=0)
      else :
         if date < pd.Timestamp("2015-01-01"):
            files = require_matches("historical lookup", "historical_pattern")
         else :
            files = require_matches("scenario lookup", "scenario_pattern")
         ds = None
         for file in files:
            if int(file.split("_")[-1][:4]) <= date.year <= int(file.split("_")[-1][9:13]):
               ds = xr.open_dataset(file, engine="netcdf4")
               ds = self.crop_time_dim(ds, date)
               break
         if ds is None:
            raise FileNotFoundError(
               f"No RCM file span matched source='{source_name}', var='{var}', date='{date}', "
               f"ssp='{ssp}' under root='{root}'."
            )
      if "x" not in ds.coords or "y" not in ds.coords:
         # The opened file has no x/y coordinate values (the ALADIN historical files only have x and y as
         # bare dimensions, which xarray labels 0, 1, 2...). Take them from a native file that carries them,
         # scenario files first, and refuse a file whose 2D lat/lon differ, so that a different layout
         # fails loudly instead of silently carrying a wrongly scaled grid. A source ships many span
         # files, so the reference is not required to be unique. Cached per instance.
         reference = self.__dict__.setdefault("_rcm_xy_reference", {})
         if source_name not in reference:
            candidates = resolve_matches("scenario_pattern") + resolve_matches("historical_pattern")
            found = None
            for file_for_xy in candidates:
               with xr.open_dataset(file_for_xy) as ds_for_xy:
                  if "x" in ds_for_xy.coords and "y" in ds_for_xy.coords:
                     found = {
                        "file": file_for_xy,
                        "x": ds_for_xy["x"].values,
                        "y": ds_for_xy["y"].values,
                        "lat": ds_for_xy["lat"].values if "lat" in ds_for_xy else None,
                        "lon": ds_for_xy["lon"].values if "lon" in ds_for_xy else None,
                     }
                     break
            if found is None:
               raise FileNotFoundError(
                  f"No native file with x/y coordinate values found for source='{source_name}', var='{var}' "
                  f"under root='{root}'; the file opened for date='{date}' has none."
               )
            reference[source_name] = found
         found = reference[source_name]
         for key in ("lat", "lon"):
            if found[key] is not None and key in ds and not np.array_equal(ds[key].values, found[key]):
               raise ValueError(
                  f"Cannot take x/y from '{Path(found['file']).name}': its 2D {key} differs from the file opened "
                  f"for date='{date}'. The two files are not on the same grid."
               )
         ds = ds.assign_coords(x = (["x"], found["x"]))
         ds = ds.assign_coords(y = (["y"], found["y"]))
      ds["x"] = ds["x"].values * 1000
      ds["y"] = ds["y"].values * 1000
      ds[var].values = self.clean_data(ds[var].values, var, units=ds[var].attrs.get("units"), data_type=spec.get("data_type", "rcm"))
      return ds

   def get_safran_dataset(self, var:str, date):
      ds = self._open_source_dataset("safran", var, date=date)
      ds = self.crop_time_dim(ds, date)
      ds[var].values = self.clean_data(ds[var].values, var, units=ds[var].attrs.get("units"), data_type="safran")
      ds[var].values = remove_countries(ds[var].values)
      return ds

   def get_eobs_dataset(self, var:str, date):
      return self.get_observation_dataset("eobs", var, date)

   def get_observation_dataset(self, source_name: str, var: str, date, skip_domain_crop: bool = False):
      spec = self.get_source_spec(source_name)
      ds = self._open_source_dataset(source_name, var, date=date)
      ds = self.crop_time_dim(ds, date)
      if spec.get("geometry") == "eobs":
         ds = standardize_eobs_geometry(ds)
         ds = ds.reindex(y=ds.lat.values[::-1])
      mask_type = spec.get("mask_type")
      if mask_type:
         ds = apply_landseamask(ds, mask_type, variables=[var], source_spec=spec)
      if not skip_domain_crop:
         ds = crop_domain_from_ds(ds, self.domain)
      ds[var].values = self.clean_data(ds[var].values, var, units=ds[var].attrs.get("units"), data_type=spec.get("data_type", source_name))
      return ds

   def crop_time_dim(self, ds, date=None):
       if date is not None:
          # v86.74 Parity Protocol: Aggregate all hours for the requested date into a Daily Mean.
          y_match = ds.time.dt.year.values == date.year
          m_match = ds.time.dt.month.values == date.month
          d_match = ds.time.dt.day.values == date.day

          indices = np.where(y_match & m_match & d_match)[0]

          if len(indices) > 0:
              # Perform Daily Mean to match archival EOBS-to-ERA5 temporal definition
              ds = ds.isel(time=indices).mean("time")
          else:
              # Final Fallback: Nearest selection via string
              print(f"WARNING: Primitive match failed for {date.date()}. Using nearest.")
              ds = ds.sel(time=date.strftime("%Y-%m-%d"), method="nearest")
              if "time" in ds.dims and ds.time.size > 1: ds = ds.mean("time")
       return ds

   def get_target_dataset(
      self,
      target:str,
      var:str="tas",
      date=None,
      source_name: str | None = None,
      skip_domain_crop: bool = False,
   ) -> xr.Dataset:
      if source_name is not None:
         ds = self.get_observation_dataset(source_name, var, date, skip_domain_crop=skip_domain_crop)
      elif target == "safran":
         ds = self.get_safran_dataset(var, date)
      elif target == "eobs":
         ds = self.get_eobs_dataset(var, date)
      elif target in SOURCE_CATALOG and self.get_source_spec(target).get("kind") == "observation":
         ds = self.get_observation_dataset(target, var, date, skip_domain_crop=skip_domain_crop)
      return ds

def return_unit(var:str):
   return get_unit(var)
