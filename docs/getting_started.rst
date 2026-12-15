Getting Started
===============

The **idownscale** project provides tools for climate downscaling that can run on
local workstations as well as HPC systems.

Installation
------------

We recommend a Conda-based setup because ``xesmf`` depends on ``ESMF``/``esmpy``
and ``SBCK`` is compiled from source against the ``eigen`` C++ headers.
``environment.yml`` installs both; ``environment-lock-linux-64.yml`` pins the exact
versions tested on Linux.

.. code-block:: bash

   conda env create -f environment.yml
   conda activate idownscale
   pip install -e .

Runtime Configuration
---------------------

The main runtime paths are configured in ``iriscc/settings.py`` and can be
overridden with environment variables at runtime.

If you need to run the workflow against an alternate settings file, you can
also point the workflow at another module. Two supported patterns are:

.. code-block:: bash

   export IDOWNSCALE_SETTINGS_MODULE=iriscc.settings_demo1_france

or:

.. code-block:: bash

   python bin/production/run_obs_workflow.py \
     --settings-module iriscc.settings_demo1_france \
     --exp exp_demo1_france \
     --steps phase1,stats

The most important overrides are:

.. code-block:: bash

   export IDOWNSCALE_RAW_DIR=/path/to/rawdata
   export IDOWNSCALE_OUTPUT_DIR=/path/to/output
   export IDOWNSCALE_GRAPHS_DIR=/path/to/graphs
   export IDOWNSCALE_REGRID_WEIGHTS_DIR=/path/to/output/regrid_weights
   export IDOWNSCALE_RUNS_DIR=/path/to/runs
   export IDOWNSCALE_PREDICTION_DIR=/path/to/prediction
   export IDOWNSCALE_METRICS_DIR=/path/to/metrics

Recommended separation when the repository lives in ``$HOME``:

.. code-block:: bash

   export IDOWNSCALE_RUNTIME_ROOT=/scratch/globc/$USER/idownscale_runtime
   export IDOWNSCALE_RAW_DIR=$IDOWNSCALE_RUNTIME_ROOT/rawdata
   export IDOWNSCALE_OUTPUT_DIR=$IDOWNSCALE_RUNTIME_ROOT/output
   export IDOWNSCALE_GRAPHS_DIR=$IDOWNSCALE_RUNTIME_ROOT/graphs
   export IDOWNSCALE_REGRID_WEIGHTS_DIR=$IDOWNSCALE_OUTPUT_DIR/regrid_weights

If ``IDOWNSCALE_RAW_DIR`` is not set explicitly, the code now uses:

1. ``repo/rawdata`` if that directory exists
2. otherwise ``$IDOWNSCALE_RUNTIME_ROOT/rawdata``

If ``IDOWNSCALE_OUTPUT_DIR`` is not set explicitly, the code now uses:

1. ``$IDOWNSCALE_RUNTIME_ROOT/output``

The repository also resolves evaluation, prediction, runs, and metrics roots
from the same settings layer. For production reruns, prefer explicit
environment overrides over editing scripts or hardcoding local paths.

Optional archival parity reference:

.. code-block:: bash

   export IDOWNSCALE_EXP5_ARCHIVE_DATASET_DIR=/path/to/archive/dataset_exp5_30y

For more detail, see:

* ``doc/ENVIRONMENT_SETUP.md``

First Workflow Run
------------------

The cleaned exp5 entrypoint is:

.. code-block:: bash

   python bin/production/run_obs_workflow.py --exp exp5 --steps phase1,stats --phase1-start-date 19850101 --phase1-end-date 19850103

If you are working on an HPC system and maintain local wrapper scripts, use
those wrappers instead of calling the Python entrypoint directly.

.. code-block:: bash

   sbatch path/to/your_local_workflow_submitter.sh

GPU is mainly useful for ``train`` and ``predict_loop``. Preprocessing and most
evaluation phases can run on CPU if GPU capacity is unavailable.

Once coarse bias correction is built, the same runner can also package raw GCM test samples
and drive downstream prediction or VALUE evaluation steps if a trained checkpoint is available.

For large grids or long phase-1 periods, the observation-target workflow can
split phase-1 generation into sequential temporal chunks instead of requiring a
single monolithic run. This is useful when the full target period is too large
for available memory.

You can enable this either ad hoc:

.. code-block:: bash

   python bin/production/run_obs_workflow.py \
     --exp exp5 \
     --steps phase1,stats \
     --phase1-chunk-days 30

or through the experiment configuration with ``phase1_chunk_days`` in
``iriscc/settings.py``.

Chunking is temporal only: the workflow still writes the standard
``sample_*.npz`` files for the full experiment period, but it computes them in
contiguous date windows one chunk at a time.

When temporal chunking is enabled, the workflow also prints a simple phase-1
plan showing which chunks are already complete and which ones still need to be
computed. This makes resume behavior much easier to audit with
``--if-exists skip``.

When adapting an existing workflow to a new target dataset or a custom
observation product, avoid copying split dates blindly from another
experiment. Before running ``compute_statistics.py``, confirm that:

* the generated ``sample_*.npz`` files cover the intended phase-1 window
* the configured train, validation, and test anchors all exist inside that
  sample range
* the split ordering is strictly ``train < val < test``

Choose split dates from the actual generated sample window, not from another
experiment's BC or training period. A practical rule is:

* use the first available sample date as ``train_start``
* choose ``val_start`` and ``test_start`` chronologically inside the same
  sample window
* prefer simple calendar boundaries when possible, for example full-year
  validation and test blocks

Example for a sample window covering ``2020-05-04`` to ``2024-12-31``:

.. code-block:: python

   train_split_dates = ["20200504", "20230101", "20240101"]

This yields:

* training: ``2020-05-04`` to ``2022-12-31``
* validation: ``2023-01-01`` to ``2023-12-31``
* test: ``2024-01-01`` to ``2024-12-31``

Each split ends the day before the next one starts, and the data loader and
``compute_statistics.py`` use the same function (``iriscc/splits.py``).

If the target grid is much finer than the static fields shipped with another
dataset family, prepare a dedicated topography file on the exact target grid
instead of reusing a coarse orography file. The helper
``bin/preprocessing/prepare_target_topography.py`` can be used for this step
with a high-resolution source such as ETOPO.

Resolved Context and Provenance
-------------------------------

The main preprocessing, training, prediction, and workflow entrypoints now emit
two complementary provenance traces:

1. A resolved-context JSON block printed to stdout between:

   * ``=== IDOWNSCALE RESOLVED CONTEXT START ===``
   * ``=== IDOWNSCALE RESOLVED CONTEXT END ===``

2. A ``.prov.json`` file on disk, with its path echoed in stdout as
   ``provenance_provjson=...``.

These traces are meant to expose the values that have historically caused
silent workflow drift:

* settings-derived directories
* explicit start and end dates
* dataset and statistics paths
* checkpoint and run directories
* experiment and model names

The ``.prov.json`` sidecars now also record:

* the raw command line used for the run
* a stable run identifier and explicit provenance schema version
* the requested and resolved settings module
* filtered ``IDOWNSCALE_*`` / ``SLURM_*`` / Python / Conda environment values
* git commit, branch, and dirty working-tree status
* Python and package versions, including key scientific dependencies such as
  ``sbck``, ``xarray``, ``numpy``, and ``scipy``
* basic runtime resource information such as CPU count, visible memory, and
  GPU inventory when available
* safe file fingerprints for critical inputs and outputs
* machine-readable artifact kinds and input/output derivation links
* parameter-origin metadata that distinguishes raw CLI inputs from resolved
  runtime settings
* model-oriented metadata such as checkpoint, sample, normalization, and
  prediction/training context when those concepts apply
* chunking metadata for partial temporal or spatial runs when those parameters
  are provided

This metadata layout is intentionally designed to align with FAIR4RS and
FAIR4ML expectations: the workflow now emits machine-actionable software,
runtime, parameter, and artifact metadata directly in the provenance sidecars
instead of leaving that information implicit in shell history or operator
memory.

For partial reruns, always pass explicit date windows. This is especially
important when running only prediction or comparison steps.

HPC note
--------

On some HPC systems, ``xesmf`` may require an additional environment variable
such as ``ESMFMKFILE`` so that ``ESMF`` / ``esmpy`` can be discovered correctly.
That path is installation-specific, so consult your local environment notes or
cluster documentation.

Typical pattern:

.. code-block:: bash

   export ESMFMKFILE=/path/to/esmf.mk
