"""The Demo 1 settings module adds an experiment and a source and rebinds nothing of the canonical settings."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "iriscc.settings_demo1_france"

SNIPPET = """
import json
from iriscc import settings as s
from iriscc import settings_base as b
out = {
    "active": s.ACTIVE_SETTINGS_MODULE,
    "has_demo1": "exp_demo1_france" in s.CONFIG,
    "cfg": {
        k: s.CONFIG["exp_demo1_france"].get(k)
        for k in ("target_vars", "shape", "train_split_dates", "gcm_source", "bc_train_hist_end_date", "ssp")
    } if "exp_demo1_france" in s.CONFIG else None,
    "target_file": str(s.CONFIG["exp_demo1_france"]["target_file"]) if "exp_demo1_france" in s.CONFIG else None,
    "orog_file": str(s.CONFIG["exp_demo1_france"]["orog_file"]) if "exp_demo1_france" in s.CONFIG else None,
    "mpi_member": s.get_source_spec("gcm_mpi-esm1-2-hr")["member_id"] if "gcm_mpi-esm1-2-hr" in s.SOURCE_CATALOG else None,
    "cnrm_label": s.get_source_spec("gcm_cnrm_cm6_1")["output_label"],
    "canonical_constants_unchanged": all(
        str(getattr(s, n)) == str(getattr(b, n))
        for n in ("TARGET_GCM_FILE", "LANDSEAMASK_GCM", "GCM_OROG_FILE", "GCM_BC_DIR")
    ),
    "cnrm_orog_still_cnrm": "CNRM" in str(s.GCM_OROG_FILE),
}
print("JSON" + json.dumps(out))
"""


def _run(extra_env=None, module=MODULE):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IDOWNSCALE_")}
    if module:
        env["IDOWNSCALE_SETTINGS_MODULE"] = module
    env.update(extra_env or {})
    result = subprocess.run(  # noqa: S603  (fixed snippet, no external input)
        [sys.executable, "-c", SNIPPET], cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout.split("JSON", 1)[1])


def test_module_adds_the_experiment_and_the_source():
    out = _run()
    assert out["active"] == MODULE
    assert out["has_demo1"] is True
    assert out["cfg"]["target_vars"] == ["tas_min"]
    assert out["cfg"]["shape"] == [64, 64] or out["cfg"]["shape"] == (64, 64)
    assert out["cfg"]["train_split_dates"] == ["20030101", "20210101", "20230101"]
    assert out["cfg"]["gcm_source"] == "gcm_mpi-esm1-2-hr"
    assert out["cfg"]["bc_train_hist_end_date"] == "2018-12-31"
    assert out["mpi_member"] == "r1i1p1f1"


def test_module_rebinds_no_canonical_constant():
    out = _run()
    assert out["canonical_constants_unchanged"] is True
    assert out["cnrm_orog_still_cnrm"] is True
    assert out["cnrm_label"] == "CNRM-CM6-1"


def test_default_settings_do_not_know_demo1():
    out = _run(module=None)
    assert out["has_demo1"] is False
    assert out["mpi_member"] is None


def test_default_files_follow_the_real_layout_and_the_environment_overrides_them():
    default = _run()
    assert default["target_file"].endswith("obs_demo1/MIN/France/tas_min_daily_2003_2024_france.nc")
    assert default["orog_file"].endswith("obs_demo1/MIN/France/elevation_etopo_obs_demo1_france1.nc")
    custom = _run({
        "IDOWNSCALE_CUSTOM_OBS_TARGET_GRID_FILE": "/data/obs.nc",
        "IDOWNSCALE_CUSTOM_OBS_TARGET_TOPOGRAPHY_FILE": "/data/orog.nc",
    })
    assert custom["target_file"] == "/data/obs.nc"
    assert custom["orog_file"] == "/data/orog.nc"
