#!/usr/bin/env bash
# ============================================================
#  Run RoboTwin evaluation with the FlowWAM flow-action policy.
#
#  Prerequisites:
#    1. Start the inference server first (in the server env):
#         cd inference/ && CHECKPOINT=... bash start_server.sh
#    2. Run this script in the RoboTwin conda environment.
#
#  This symlinks the policy package into ${ROBOTWIN_ROOT}/policy/flowwam
#  and calls RoboTwin's stock script/eval_policy.py — no RoboTwin source
#  changes are required.
#
#  Usage:
#    ROBOTWIN_ROOT=/path/to/RoboTwin bash eval.sh <task_name> <task_config> <seed> <gpu_id>
#  Example:
#    ROBOTWIN_ROOT=/path/to/RoboTwin bash eval.sh place_dual_shoes demo_clean 0 0
# ============================================================
set -euo pipefail

POLICY_NAME="${POLICY_NAME:-flowwam}"
TASK_NAME=${1:?"arg 1: task_name"}
TASK_CONFIG=${2:?"arg 2: task_config (e.g. demo_clean)"}
SEED=${3:-0}
GPU_ID=${4:-0}

ROBOTWIN_ROOT="${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT to your RoboTwin checkout}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
EVAL_POLICY_ENTRYPOINT="${SCRIPT_DIR}/eval_policy_entrypoint.py"
[[ -f "${EVAL_POLICY_ENTRYPOINT}" ]] || {
    echo "missing evaluator entrypoint: ${EVAL_POLICY_ENTRYPOINT}" >&2
    exit 2
}

export CUDA_VISIBLE_DEVICES=${GPU_ID}

# Server connection (must match start_server.sh).
SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
SERVER_PORT="${SERVER_PORT:-8000}"
# Execute EXECUTE_WINDOW actions per replan; chunk = 1 anchor + EXECUTE_WINDOW.
EXECUTE_WINDOW="${EXECUTE_WINDOW:-25}"
ACTION_CHUNK_SIZE=$((1 + EXECUTE_WINDOW))
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-100}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-}"
SKIP_GET_OBS_WITHIN_REPLAN="${SKIP_GET_OBS_WITHIN_REPLAN:-true}"
[[ "${EVAL_NUM_EPISODES}" =~ ^[1-9][0-9]*$ ]] || {
    echo "EVAL_NUM_EPISODES must be a positive integer" >&2
    exit 2
}

# SAPIEN/glvnd EGL compatibility.  Do not force a Mesa-only manifest
# directory: when NVIDIA's JSON is absent SAPIEN can supply its bundled one.
for EGL_VENDOR_JSON in \
    /usr/share/glvnd/egl_vendor.d/*nvidia*.json \
    /etc/glvnd/egl_vendor.d/*nvidia*.json; do
    if [ -f "${EGL_VENDOR_JSON}" ]; then
        export __EGL_VENDOR_LIBRARY_DIRS="$(dirname "${EGL_VENDOR_JSON}")"
        break
    fi
done
# SAPIEN renders headless via Vulkan; point it at the NVIDIA ICD if present.
if [ -f "/etc/vulkan/icd.d/nvidia_icd.json" ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}"
elif [ -f "/usr/share/vulkan/icd.d/nvidia_icd.json" ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
fi
# Reach the local inference server directly even when an http(s) proxy is set.
export no_proxy="${SERVER_HOST},127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"

# Register the policy package with RoboTwin (additive; no source changes).
POLICY_LINK="${ROBOTWIN_ROOT}/policy/${POLICY_NAME}"
if [ ! -e "${POLICY_LINK}" ]; then
    ln -sfn "${SCRIPT_DIR}" "${POLICY_LINK}"
    echo "Symlinked ${POLICY_LINK} -> ${SCRIPT_DIR}"
fi

cd "${ROBOTWIN_ROOT}"

EXTRA_OVERRIDES=(
    --eval_num_episodes "${EVAL_NUM_EPISODES}"
    --skip_get_obs_within_replan "${SKIP_GET_OBS_WITHIN_REPLAN}"
)
if [ -n "${EVAL_OUTPUT_DIR}" ]; then
    mkdir -p "${EVAL_OUTPUT_DIR}"
    EXTRA_OVERRIDES+=(--eval_output_dir "${EVAL_OUTPUT_DIR}")
fi

# Use xvfb-run only if installed; otherwise run directly (SAPIEN renders
# headless via Vulkan/EGL and needs no virtual display).
RUN_PREFIX=""
if command -v xvfb-run >/dev/null 2>&1; then
    RUN_PREFIX="xvfb-run -a"
fi

PYTHONWARNINGS=ignore::UserWarning \
${RUN_PREFIX} "${PYTHON}" "${EVAL_POLICY_ENTRYPOINT}" script/eval_policy.py \
    --config "policy/${POLICY_NAME}/deploy_policy.yml" \
    --overrides \
    --task_name "${TASK_NAME}" \
    --task_config "${TASK_CONFIG}" \
    --ckpt_setting "${POLICY_NAME}" \
    --seed "${SEED}" \
    --policy_name "${POLICY_NAME}" \
    --server_host "${SERVER_HOST}" \
    --server_port "${SERVER_PORT}" \
    --action_chunk_size "${ACTION_CHUNK_SIZE}" \
    "${EXTRA_OVERRIDES[@]}"

echo ""
echo "========== Evaluation complete: ${TASK_NAME} / ${TASK_CONFIG} =========="
echo "  Results: ${EVAL_OUTPUT_DIR:-${ROBOTWIN_ROOT}/eval_result/${TASK_NAME}/${POLICY_NAME}/${TASK_CONFIG}/}"

