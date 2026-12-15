Troubleshooting
===============

Symptoms seen in practice and where to look first. Each entry points to the
convention that was broken (see :doc:`data_conventions`) and the check that
detects it (see :doc:`validation`).

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - Symptom
     - Likely cause
     - First check
   * - Low time-mean correlation and a large bias, with the vertically flipped
       orientation correlating better than the identity
     - The predictor or the target in the training samples is flipped north-south
     - ``check_sample_alignment.py`` (check 1)
   * - Good scores with a reanalysis predictor, poor scores with climate-model
       inputs
     - A channel of the climate-model samples is misaligned, often the static
       elevation field, or the input is in other units
     - ``check_static_alignment.py`` (check 2); ``check_sample_alignment.py`` on each sample set
   * - Monthly means of a predictor file are flat over several months
     - The input file for that period is corrupted
     - ``check_input_vs_obs.py`` (check 4)
   * - Training or validation loss is NaN, or a warning about all-zero targets
     - Some days have no finite target pixel
     - ``check_target_vs_obs.py`` lists them (check 3)
   * - Fewer samples than days, or a batch with no targets
     - A date selection returned nothing, for example a position slice on an
       unsorted time axis
     - ``check_target_vs_obs.py`` reports missing samples and the time-axis order (check 3)
   * - A constant offset of 273.15 between two otherwise equal fields
     - One side is in degrees Celsius and the other in kelvin
     - ``--offset`` of ``check_target_vs_obs.py``; the tools of checks 4 and 6 convert and report it
   * - A regridded field is flipped although the inputs look right
     - A stored weights file was reused for a grid with the opposite axis
       direction
     - ``check_weights_orientation.py`` (check 5); rebuild the weights without reuse
   * - ``size mismatch for model.encoder1...`` when loading an older checkpoint
     - The checkpoint was trained before the network width became the option
       ``--init-features`` and does not record it
     - Nothing to do: the width is read from the saved weights and reported on
       the log line ``init_features not recorded in the checkpoint``. New runs
       record it in the checkpoint and in the provenance.
