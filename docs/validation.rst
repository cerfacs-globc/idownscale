Validation
==========

Checks to run on inputs, samples and results. They exist to catch the problems
that do not raise an error: a flipped channel, a misaligned static field, a
corrupted input year, a unit mismatch, a misselected day. The conventions behind
each check are in :doc:`data_conventions`.

This page assumes a checkout that contains the tools below (the release or
branch that ships ``iriscc/validation_checks.py``). Run every command from the
repository root, inside the project Python environment.

What is bundled and what stays manual
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 6 34 30 30

   * - #
     - Check
     - Tool
     - Status
   * - 1
     - Channel alignment (predictor against target)
     - ``bin/preprocessing/check_sample_alignment.py``
     - Bundled. Run by hand after each sample build.
   * - 2
     - Static channel against a reference sample set
     - ``bin/preprocessing/check_static_alignment.py``
     - Bundled. Run by hand.
   * - 3
     - Target ``y`` against the observation file, by date
     - ``bin/preprocessing/check_target_vs_obs.py``
     - Bundled. Run by hand.
   * - 4
     - Input year against observations
     - ``bin/preprocessing/check_input_vs_obs.py``
     - Bundled. Run by hand, once per new or regenerated year.
   * - 5, 6
     - Orientation line and masked, weighted bias
     - ``bin/evaluation/check_prediction_vs_obs.py``
     - Bundled. Run by hand after each prediction.
   * - -
     - Regridding weights orientation
     - ``bin/utils/check_weights_orientation.py``
     - Bundled. Run by hand when weights are reused.
   * - 7
     - Independent test years
     - none
     - Manual: choose the years from the split dates of the experiment.
   * - 8
     - Both driving conditions
     - none
     - Manual: run the prediction twice (reanalysis and climate model inputs) and run check 5, 6 on each.
   * - -
     - Thresholds and the decision to stop
     - none
     - Manual: the tools print numbers and ``OK`` or ``FAILED``; they cannot know the right thresholds for a new variable.

Every bundled tool exits with code 0 when the check passes and 1 when it fails,
so it can be used in a batch script. They read files only and never write into
the data directories. Heavy reads (several years of daily fields) belong in a
batch job, not on a login node.

Before training
---------------

1. **Channel alignment.** On a sample set, correlate the time-mean predictor map
   with the time-mean target map in four orientations. The unflipped
   orientation must win::

      python bin/preprocessing/check_sample_alignment.py <sample_dir> --x-channel 1 --n-samples 60

2. **Static fields.** Compare the elevation channel (channel 0) with the same
   channel of a sample set known to be aligned. Samples are matched by file
   name. The tool fails when the stored orientation does not match the
   reference::

      python bin/preprocessing/check_static_alignment.py <sample_dir> --reference-dir <aligned_sample_dir> --channel 0

3. **Target against observations.** Compare ``y`` of each sample with the
   observations of the same date, selected by label (the observation file may
   have a descending latitude and an unsorted time axis). Use ``--offset`` for a
   constant unit difference (273.15 for samples in kelvin against observations
   in degrees Celsius). Days without a finite target are listed and are not
   failures::

      python bin/preprocessing/check_target_vs_obs.py <sample_dir> --obs <obs.nc> --start 2003-01-01 --end 2024-12-31 --offset 273.15

4. **Inputs against observations, by year.** Monthly bias and RMSE of one input
   year (a yearly ERA5 file for example) against observations on the
   observation grid. Run it for the new year and for one or two normal years,
   and compare. Months beyond ``--bias-limit`` or ``--rmse-limit`` are
   flagged::

      python bin/preprocessing/check_input_vs_obs.py --input <input_year.nc> --obs <obs.nc> --year 2023

   .. note::

      Example (daily minimum temperature, ERA5 against station-based
      observations over France): the monthly bias was +0.7 to +1.6 K and the
      RMSE 1.8 to 2.5 K in normal years. A corrupted year gave a bias of -4.8 to
      -6.2 K and an RMSE up to 7.4 K in several months.

5. **Regridding weights (only when weights are reused).** For each stored
   weights file, tell whether the latitude and longitude directions of source
   and target are the same or opposite. The grid sizes are read from the file
   name. ``opposite`` on latitude means a reused file flips the field when both
   grids are ascending::

      python bin/utils/check_weights_orientation.py <weights_dir> <weights_file_1.nc> <weights_file_2.nc>

   Weights files are reused only when the signature in their name includes the
   axis directions (see :doc:`data_conventions`); a file written before that
   change should be deleted and rebuilt rather than checked.

After prediction
----------------

6. **Orientation line, masked and weighted bias.** One command prints the
   cos(latitude)-weighted difference of means over land for all days, summer and
   winter, and the time-mean correlation between prediction and observations
   for the identity, vertically flipped and horizontally flipped orientations.
   The identity must dominate. Prediction and observations are matched by date
   and by coordinates; the tool stops if the coordinates differ::

      python bin/evaluation/check_prediction_vs_obs.py --pred <prediction.nc> --obs <obs.nc> --mask-file <land_mask.nc> --start 2023-01-01 --end 2024-12-31

7. **Independent years (manual).** Report headline scores on test years used
   neither for training nor for validation: pass those years in ``--start`` and
   ``--end``. Scores on training or validation years are optimistic and are
   labelled as such.
8. **Both driving conditions (manual).** Evaluate the model with a perfect
   predictor (reanalysis) and with the climate-model inputs, running the command
   of check 6 on each prediction file. A model that is good on the first and
   bad on the second usually has a problem in the climate-model path
   (misaligned static field, bias-corrected input, unit).

Thresholds depend on the variable and the domain. Derive them from a reference
run, record them with the experiment, and keep the example values on this page
as orders of magnitude only.

Interpreting a failure
----------------------

See :doc:`troubleshooting` for the usual symptoms and their causes.
