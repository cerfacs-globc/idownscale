#!/bin/bash
#SBATCH --job-name=exp_demo1_france
#SBATCH --partition=bigmem2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=36:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

##SBATCH --gres=gpu:1

set -euo pipefail


##SBATCH --partition=gpua30
##SBATCH --gres=gpu:1

# ================================================================
# GCM exp_demo1 workflow launcher for Kraken
# ================================================================

echo "============================================================"
echo " Initialising SLURM job"
echo "============================================================"

# ================================================================
# Project paths
# ================================================================

# IMPORTANT:
# Do not derive this from BASH_SOURCE or SLURM_SUBMIT_DIR.
# Kraken may execute the submitted script through /var/spool.
#
# Actual repository:
#   /home/globc/langue/idownscale
#
REPO_ROOT="/home/globc/langue/idownscale"

ENTRYPOINT="${REPO_ROOT}/bin/production/run_obs_workflow.py"
#ENTRYPOINT="${REPO_ROOT}/bin/preprocessing/bias_correction_ibicus.py"


# ================================================================
# Scratch / runtime paths
# ================================================================

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/globc/${USER}}"

RUNTIME_ROOT="${IDOWNSCALE_RUNTIME_ROOT:-${SCRATCH_ROOT}/idownscale_runtime}"
RAW_ROOT="${IDOWNSCALE_RAW_DIR:-${SCRATCH_ROOT}/idownscale_rawdata}"

export IDOWNSCALE_RUNTIME_ROOT="${RUNTIME_ROOT}"
export IDOWNSCALE_OUTPUT_DIR="${IDOWNSCALE_OUTPUT_DIR:-${RUNTIME_ROOT}/output}"
export IDOWNSCALE_REGRID_WEIGHTS_DIR="${IDOWNSCALE_REGRID_WEIGHTS_DIR:-${IDOWNSCALE_OUTPUT_DIR}/regrid_weights}"

# ================================================================
# Custom observation source
# ================================================================

export IDOWNSCALE_CUSTOM_OBS_DIR="/scratch/globc/langue/idownscale_rawdata/obs_demo1/AVG"

export IDOWNSCALE_CUSTOM_OBS_GEOMETRY="regular_latlon"
export IDOWNSCALE_CUSTOM_OBS_DATA_TYPE="custom"

export IDOWNSCALE_CUSTOM_OBS_TARGET_GRID_FILE="/scratch/globc/langue/idownscale_rawdata/obs_demo1/AVG/tas_mean_daily_2003_2024_Europe.nc"

export IDOWNSCALE_CUSTOM_OBS_TARGET_TOPOGRAPHY_FILE="/scratch/globc/langue/idownscale_rawdata/obs_demo1/AVG/elevation_etopo_obs_demo1_Europe1.nc"

export IDOWNSCALE_CUSTOM_OBS_MASK_TYPE="custom"

export IDOWNSCALE_CUSTOM_OBS_MASK_FILE="/scratch/globc/langue/idownscale_rawdata/obs_demo1/AVG/land_sea_mask_etopo_2022_demo1_Europe1.nc"

export IDOWNSCALE_CUSTOM_OBS_MASK_VAR="mask"

export IDOWNSCALE_CUSTOM_OBS_MASK_GEOMETRY="regular_latlon"

export IDOWNSCALE_CUSTOM_OBS_MASK_RULE="drop_eq_0"

export IDOWNSCALE_CUSTOM_OBS_GLOB_PATTERN="{var}_daily_*.nc"


echo
echo "Custom observation configuration"
echo "  Directory         : ${IDOWNSCALE_CUSTOM_OBS_DIR}"
echo "  Geometry          : ${IDOWNSCALE_CUSTOM_OBS_GEOMETRY}"
echo "  Data type         : ${IDOWNSCALE_CUSTOM_OBS_DATA_TYPE}"
echo "  Target grid       : ${IDOWNSCALE_CUSTOM_OBS_TARGET_GRID_FILE}"
echo "  Target topography : ${IDOWNSCALE_CUSTOM_OBS_TARGET_TOPOGRAPHY_FILE}"
echo "  Mask file         : ${IDOWNSCALE_CUSTOM_OBS_MASK_FILE}"
echo "  Mask variable     : ${IDOWNSCALE_CUSTOM_OBS_MASK_VAR}"
echo "  Mask rule         : ${IDOWNSCALE_CUSTOM_OBS_MASK_RULE}"
echo "  Glob pattern      : ${IDOWNSCALE_CUSTOM_OBS_GLOB_PATTERN}"

echo
echo "Observation files:"
ls -lh "${IDOWNSCALE_CUSTOM_OBS_DIR}"


# Prefer repository rawdata if it exists.
if [[ -z "${IDOWNSCALE_RAW_DIR:-}" && -d "${REPO_ROOT}/rawdata" ]]; then
    export IDOWNSCALE_RAW_DIR="${REPO_ROOT}/rawdata"
else
    export IDOWNSCALE_RAW_DIR="${RAW_ROOT}"
fi

# ================================================================
# Python environment
# ================================================================

unset PYTHONHOME
export PYTHONNOUSERSITE=1

# Default environment used on Kraken.
IDOWNSCALE_VENV_PATH="${IDOWNSCALE_VENV_PATH:-/scratch/globc/page/idownscale_envs/kraken_gpu_py312_v1}"

export IDOWNSCALE_VENV_PATH

if [[ ! -d "${IDOWNSCALE_VENV_PATH}" ]]; then
    echo "ERROR: Python environment does not exist:"
    echo "       ${IDOWNSCALE_VENV_PATH}" >&2
    exit 1
fi

PYTHON_BIN="${IDOWNSCALE_VENV_PATH}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "ERROR: Python executable does not exist:"
    echo "       ${PYTHON_BIN}" >&2
    exit 1
fi

export PYTHON_BIN

# Activate environment so PATH is consistent with PYTHON_BIN.
if [[ -f "${IDOWNSCALE_VENV_PATH}/bin/activate" ]]; then
    source "${IDOWNSCALE_VENV_PATH}/bin/activate"
fi

# ================================================================
# Experiment configuration
# ================================================================

EXP="${EXP:-exp_demo1_avg_Europe}"
VAR="${VAR:-tas_mean}"
SSP="${SSP:-ssp585}"
SIMU="${SIMU:-gcm}"
SIMU_TEST="${SIMU_TEST:-gcm_bc}"
PHASE1_CHUNK_DAYS="${PHASE1_CHUNK_DAYS:-10}"
PHASE1_START_DATE="${PHASE1_START_DATE:-20030101}"
PHASE1_END_DATE="${PHASE1_END_DATE:-20241231}"
TEST_NAME="${TEST_NAME:-unet_exp_demo1}"
PREDICT_START_DATE="${PREDICT_START_DATE:-20190101}"
PREDICT_END_DATE="${PREDICT_END_DATE:-20391231}"


# Full workflow.
#
# You can override this at submission time:
#
# sbatch --export=ALL,STEPS=phase1,stats slurm_exp_demo1_gcm.sh
#

STEPS="${STEPS:-value_metrics}"

#STEPS="${STEPS:-bc_dataset,bc_apply}"

#STEPS="${STEPS:-raw_dataset,pp_dataset,predict_loop,metrics_day,metrics_month,value_metrics,plot_metrics_day,plot_metrics_month,compare_suite}"


# Permit "__" as an alternative separator.
STEPS="${STEPS//__/,}"

#SKIP_EXISTING="${SKIP_EXISTING:-skip-existing}"
#IF_EXISTS="${IF_EXISTS:-skip-existing}"
IF_EXISTS="${IF_EXISTS:-overwrite}"

# ================================================================
# Training configuration
# ================================================================

TRAIN_MAX_EPOCH="${TRAIN_MAX_EPOCH:-25}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
TRAIN_LEARNING_RATE="${TRAIN_LEARNING_RATE:-0.0001}"
TRAIN_MODEL="${TRAIN_MODEL:-unet}"

TRAIN_LOSS="${TRAIN_LOSS:-}"
TRAIN_OUTPUT_NORM="${TRAIN_OUTPUT_NORM:-1}"

# ================================================================
# SLURM / environment diagnostics
# ================================================================

mkdir -p "${REPO_ROOT}/slurm_logs"

cd "${REPO_ROOT}"

echo
echo "============================================================"
echo " GCM exp_demo1 workflow"
echo "============================================================"
echo
echo "SLURM"
echo "  Job ID          : ${SLURM_JOB_ID:-unknown}"
echo "  Job name        : ${SLURM_JOB_NAME:-unknown}"
echo "  Node            : $(hostname)"
echo "  Partition       : ${SLURM_JOB_PARTITION:-unknown}"
echo
echo "Paths"
echo "  Repository      : ${REPO_ROOT}"
echo "  Entrypoint      : ${ENTRYPOINT}"
echo "  Runtime root    : ${IDOWNSCALE_RUNTIME_ROOT}"
echo "  Raw data        : ${IDOWNSCALE_RAW_DIR}"
echo "  Output          : ${IDOWNSCALE_OUTPUT_DIR}"
echo "  Regrid weights  : ${IDOWNSCALE_REGRID_WEIGHTS_DIR}"
echo
echo "Python"
echo "  Environment     : ${IDOWNSCALE_VENV_PATH}"
echo "  Python          : ${PYTHON_BIN}"
echo
echo "Experiment"
echo "  EXP             : ${EXP}"
echo "  VAR             : ${VAR}"
echo "  SSP             : ${SSP}"
echo "  SIMU            : ${SIMU}"
echo "  TEST_NAME       : ${TEST_NAME}"
echo "  STEPS           : ${STEPS}"
echo "  IF_EXISTS       : ${IF_EXISTS}"
echo
echo "Training"
echo "  Model           : ${TRAIN_MODEL}"
echo "  Max epochs      : ${TRAIN_MAX_EPOCH}"
echo "  Batch size      : ${TRAIN_BATCH_SIZE}"
echo "  Learning rate   : ${TRAIN_LEARNING_RATE}"
echo "============================================================"
echo

# ================================================================
# Validate repository
# ================================================================

echo "[check] Repository"

if [[ ! -d "${REPO_ROOT}" ]]; then
    echo "ERROR: repository does not exist:"
    echo "       ${REPO_ROOT}" >&2
    exit 1
fi

if [[ ! -d "${REPO_ROOT}/bin" ]]; then
    echo "ERROR: bin directory not found:"
    echo "       ${REPO_ROOT}/bin" >&2
    exit 1
fi

if [[ ! -d "${REPO_ROOT}/bin/production" ]]; then
    echo "ERROR: production directory not found:"
    echo "       ${REPO_ROOT}/bin/production" >&2
    exit 1
fi

if [[ ! -f "${ENTRYPOINT}" ]]; then
    echo "ERROR: workflow entrypoint not found:"
    echo "       ${ENTRYPOINT}" >&2

    echo
    echo "Contents of bin/production:"
    ls -la "${REPO_ROOT}/bin/production" >&2 || true

    exit 1
fi

echo "  OK: ${ENTRYPOINT}"PREDICT_START_DATE

# ================================================================
# Validate Python
# ================================================================

echo "[check] Python"

"${PYTHON_BIN}" --version

"${PYTHON_BIN}" - <<'PY'
import sys

print("  executable:", sys.executable)
print("  version   :", sys.version.replace("\n", " "))

try:
    import torch
    print("  torch     :", torch.__version__)
    print("  CUDA      :", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("  GPU       :", torch.cuda.get_device_name(0))
except Exception as exc:
    print("  torch check failed:", repr(exc))
PY

# ================================================================
# Build command
# ================================================================


CMD=(
    "${PYTHON_BIN}"
    "${ENTRYPOINT}"
    --exp "${EXP}"
    --var "${VAR}"
    --ssp "${SSP}"
    --simu "${SIMU}"
    --simu-test "${SIMU_TEST}"
    --test-name "${TEST_NAME}"
    --phase1-chunk-days "$PHASE1_CHUNK_DAYS"
    --phase1_start_date "${PHASE1_START_DATE}"
    --phase1_end_date "${PHASE1_END_DATE}"
    --predict-start-date "${PREDICT_START_DATE}"
    --predict-end-date "${PREDICT_END_DATE}"
    --steps "${STEPS}"
    --if-exists "${IF_EXISTS}"
    --train-max-epoch "${TRAIN_MAX_EPOCH}"
    --train-batch-size "${TRAIN_BATCH_SIZE}"
    --train-learning-rate "${TRAIN_LEARNING_RATE}"
    --train-model "${TRAIN_MODEL}"
)

################## bc apply config ############
#CMD=(
#    "${PYTHON_BIN}"
#    "${ENTRYPOINT}"
#    --exp "${EXP}"
#    --var "${VAR}"
#    --ssp "${SSP}"
#    --simu "${SIMU}"
#    --startdate "${STARTDATE}"
#    --enddate "${ENDDATE}"
#    --skip-existing 
#)

if [[ -n "${TRAIN_LOSS}" ]]; then
    CMD+=(
        --train-loss
        "${TRAIN_LOSS}"
    )
fi

if [[ "${TRAIN_OUTPUT_NORM}" == "1" ]]; then
    CMD+=(
        --train-output-norm
    )
fi

# ================================================================
# Print command
# ================================================================

echo
echo "============================================================"
echo " Workflow command"
echo "============================================================"

printf '  %q ' "${CMD[@]}"
echo
echo

# ================================================================
# Run workflow
# ================================================================
START_TIME=$(date +%s)

echo "============================================================"
echo " Starting workflow"
echo "============================================================"
echo "Start: $(date)"
echo "============================================================"
echo

"${CMD[@]}"

# ================================================================
# Successful completion
# ================================================================

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo
echo "============================================================"
echo " Workflow completed successfully"
echo "============================================================"
echo "End time       : $(date)"
echo "Job ID         : ${SLURM_JOB_ID:-unknown}"
echo "Elapsed        : ${ELAPSED} seconds"
echo "============================================================"


