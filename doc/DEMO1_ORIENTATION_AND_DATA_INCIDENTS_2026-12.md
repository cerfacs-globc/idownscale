# Demo 1 (tas_min, France) – orientation and data incidents, December 2026

Experiment-specific notes (`exp_demo1_france`, MPI-ESM1-2-HR ssp585). The general rules these incidents led to are in the
rtd pages *Data conventions*, *Validation* and *Troubleshooting*.

## 1. ERA5 channel flipped north-south in the phase-1 France samples
- Detect: correlation of predictor channel `x[1]` with `y` on one sample: about 0.85 aligned; -0.09 as stored and 0.85 after `flipud` when flipped. Europe sets were aligned.
- Cause: not established; no orientation convention was enforced where samples are written.
- Fix: align by coordinates when building samples.

## 2. Elevation channel flipped north-south in `dataset_bc`
- Symptom: good on ERA5-driven inputs, bad on GCM-driven inputs (2019-2024: bias +0.6 K, time-mean correlation about 0.58, against about -0.3 K and 0.96 once corrected).
- Detect: correlation of `x[0]` with the elevation of a phase-1 sample of the same grid: 0.02 flipped, 1.00 aligned; overlap of finite elevation pixels with the land mask of `y`.
- Cause: `bias_correction_ibicus.py` and `bias_correction_sbck.py` read the elevation file as stored (latitude descending) while the predictor is latitude ascending.
- Fix: read elevation by coordinates; rebuild every `dataset_bc` made before the fix.

## 3. ERA5 tas_min 2023 wrong from February to October
- Symptom: flat monthly means (France box about 282.8 K in June-August); bias against obs -4.8 to -6.2 K in June-September, RMSE up to 7.4 K.
- Status: regenerated 2026-12-11; new file bias +0.7 to +1.0 K, RMSE 1.7 to 1.9 K. Samples built from the old file must be rebuilt before any ERA5-driven test on 2023.

## 4. Observation target file (`tas_min_daily_2003_2024_france.nc`)
- Time axis unsorted: day of month first, then month (660 order breaks); labels are correct.
- All-NaN days: 2006-03-01, 2009-07-18, 2022-05-24.
- Units: file in degC, stored `y` in K (offset exactly 273.15).
- Checked: `y` equals the obs of the same date on all 8036 days of the phase-1 samples and all 2192 days of the 2019-2024 `dataset_bc` set.

## 5. Regrid weights name ignores axis order (hazard, no failure observed)
- Weights file names use point counts and min/max of lat and lon, not the axis direction; with `reuse_weights=True` a file written for a descending axis could be reused for an ascending one.

## Reference results after the fixes (test years 2023-2024, land, cos(lat)-weighted difference of means vs obs)
| Run | bias (K) | time-mean correlation |
|---|---|---|
| CDFt | -0.348 | 0.991 |
| UNet+BC, fixed (width 16, 3 seeds, mean) | -0.332 | 0.960 |
| UNet, fixed (width 16, 3 seeds, mean) | -0.430 | 0.915 |
| UNet+BC, trained on flipped samples (width 16) | -1.161 | 0.704 |
