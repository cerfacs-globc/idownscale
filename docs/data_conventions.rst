Data conventions
================

The pipeline combines files from several sources (reanalyses, climate models,
observations) that do not share an orientation, a unit or a time ordering. Every
step that reads or writes data follows the conventions below. They are written
as rules because breaking one of them rarely raises an error: it produces a
model that trains, predicts and scores without complaint while learning or
being scored on misaligned data.

Sample layout
-------------

A sample is a ``sample_YYYYMMDD.npz`` file with two arrays:

* ``x`` with shape ``(channels, lat, lon)``. The channels follow the
  ``input_vars`` of the experiment (for the current experiments the static
  elevation field comes first, then the predictor variables).
* ``y`` with shape ``(1, lat, lon)``, the target on the same grid.

All channels of one sample share one grid. A sample set must not mix grids,
orientations or units between channels.

Orientation
-----------

* In samples and predictions, latitude is **ascending**: the first row is the
  southernmost.
* Source files may use either direction (reanalyses commonly store latitude
  descending). Never rely on the stored direction. Select and align by the
  coordinate values, so that two arrays that describe the same grid are
  compared point by point.
* Static fields (elevation, land-sea mask) go through exactly the same
  alignment as the predictor. Reading a static field with ``.values`` and
  stacking it with an aligned predictor is the typical way to produce a flipped
  channel.
* Comparing a prediction with observations must match both by coordinates. A
  comparison by array position is only valid after both arrays have been sorted
  the same way.

Units
-----

* Temperatures are stored in kelvin.
* Source files may be in degrees Celsius or other units. The conversion is
  declared per variable, not inferred from the variable name and not applied
  only for one spelling of the name.
* When a result is compared with observations, check that both sides share
  the unit. A constant offset of exactly 273.15 between two otherwise equal
  fields means a unit difference, not an error in the data.

Time
----

* Select days by their **date label**. Never assume that a file is sorted.
* A file whose time axis is not monotonic is valid input, but slicing it by
  position gives wrong or empty results. Sort it or build a label-to-index map
  before selecting.
* Check for duplicate dates and for missing dates, and report them.
* A requested date that is not available must raise or be reported; it is not
  skipped silently.

Missing and invalid days
------------------------

* A day whose target has no finite pixel produces an all-zero target after
  filling. Such days are detected when the samples are built and either excluded
  explicitly with a logged list of dates, or kept with a loss that ignores
  them. They are never passed to the loss as ordinary samples.
* Split periods for training, validation and test are explicit in the experiment
  configuration. Headline scores use test years only.

Regridding weights
------------------

* A weights file belongs to one source grid and one target grid, **including
  the axis direction** of each. Its name must encode that identity.
* Reuse a weights file only when the name matches both grids. A global default
  of reuse is unsafe unless the name includes the axis direction.
* The name ends with a content digest of the masks, the cell bounds and the
  coordinates of both grids, so two grids that look alike but differ in mask or
  coordinates never share a file. Files written by earlier versions, whose names
  carry no digest, are not read any more and can be deleted.
* A file is written under a temporary name in the same folder and moved into
  place in one step. Jobs running in parallel therefore never read a
  half-written file, and two jobs that need the same weights at the same time
  each end up with a complete file.

Experiment configuration
------------------------

* Each experiment declares its own target file, orography file, mask,
  variable, source models and domains. Shared module-level constants are not
  edited per experiment.
* The grid shape is read from the target grid, not typed into the configuration.
* A model checkpoint and the settings it was trained with (network width, seed,
  sample folder, code revision) are recorded with the run.
