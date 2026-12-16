import ast
import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from iriscc.datautils import Data, mask_reference_variable
from iriscc.variables import DEFAULT_VARIABLES


def _ds(**vars_):
    return xr.Dataset({k: (("lat", "lon"), np.array([[1.0, np.nan], [2.0, 3.0]])) for k in vars_})


def test_mask_var_inferred_when_single_variable():
    assert mask_reference_variable(_ds(tas_min=1)) == "tas_min"


def test_mask_var_explicit_wins():
    assert mask_reference_variable(_ds(a=1, b=1), "b") == "b"


def test_mask_var_ambiguous_raises():
    with pytest.raises(ValueError, match="pass mask_var"):
        mask_reference_variable(_ds(a=1, b=1))


def test_mask_var_missing_raises():
    with pytest.raises(ValueError, match="not in the target"):
        mask_reference_variable(_ds(a=1), "zzz")


def test_gcm_source_required():
    with pytest.raises(ValueError, match="no GCM source"):
        Data().get_gcm_dataset("tas", None)


_ROOT = Path(__file__).resolve().parents[1]
# Generic code: it must work for any registered variable, so it never spells one out.
_GENERIC_FILES = [
    "bin/preprocessing/bias_correction_ibicus.py",
    "bin/preprocessing/bias_correction_sbck.py",
    "bin/preprocessing/aladin_reformat_target.py",
    "bin/evaluation/compute_value_metrics.py",
    "bin/evaluation/compute_test_metrics_day_fast.py",
    "iriscc/hparams.py",
    "bin/preprocessing/build_dataset_bc.py",
    "bin/preprocessing/build_dataset_pp.py",
    "bin/evaluation/validate_bc_outputs.py",
    # run_obs_workflow.py is left out on purpose: its --speed-var/--u-var/--v-var wind-product options default to wind names.
    "bin/evaluation/plot_obs_distribution_comparison.py",
    "bin/evaluation/run_obs_comparison_suite.py",
    "bin/production/probe_rcm_future_parity_modes.py",
]
_NAME_PREFIX = re.compile("^(" + "|".join(re.escape(n) for n in DEFAULT_VARIABLES) + r")[*]")


def _spelled_out_variables(relative_path):
    tree = ast.parse((_ROOT / relative_path).read_text())
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in DEFAULT_VARIABLES or _NAME_PREFIX.match(node.value):
                hits.append((node.lineno, node.value))
        elif isinstance(node, ast.Attribute) and node.attr in DEFAULT_VARIABLES:
            hits.append((node.lineno, f".{node.attr}"))
        elif isinstance(node, ast.keyword) and node.arg in DEFAULT_VARIABLES:
            hits.append((node.value.lineno, f"{node.arg}="))
    return hits


@pytest.mark.parametrize("relative_path", _GENERIC_FILES)
def test_generic_code_does_not_spell_out_variable_names(relative_path):
    assert _spelled_out_variables(relative_path) == []
