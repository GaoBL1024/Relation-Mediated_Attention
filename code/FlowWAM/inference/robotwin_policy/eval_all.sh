#!/usr/bin/env bash
# ============================================================
#  Run FlowWAM evaluation on all 50 RoboTwin tasks, optionally
#  sharded across GPUs (one inference server per GPU).
#
#  Prerequisite — start one server per GPU first (server env):
#    1 GPU:   CHECKPOINT=... bash inference/start_server.sh
#    N GPUs:  for g in $(seq 0 $((N-1))); do \
#               CUDA_VISIBLE_DEVICES=$g PORT=$((8000+g)) CHECKPOINT=... \
#               bash inference/start_server.sh & done
#
#  Then, in the RoboTwin env:
#    ROBOTWIN_ROOT=/path/to/RoboTwin bash eval_all.sh [task_config] [seed]
#
#  Env:
#    NUM_GPUS   number of GPUs / servers (default 1)
#    PORT_BASE  first server port (default 8000); GPU g uses PORT_BASE + g
#    SKIP_COMPLETED_TASKS  skip task directories with a complete result (default false)
#    EVAL_TASK_NAMES  optional space-separated subset of the canonical 50 tasks
# ============================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_CONFIG="${1:-demo_clean}"
SEED="${2:-0}"
NUM_GPUS="${NUM_GPUS:-1}"
PORT_BASE="${PORT_BASE:-8000}"
TASK_SHARD_RANK="${TASK_SHARD_RANK:-0}"
TASK_SHARD_COUNT="${TASK_SHARD_COUNT:-1}"
EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-}"
SKIP_COMPLETED_TASKS="${SKIP_COMPLETED_TASKS:-false}"
EVAL_TASK_NAMES="${EVAL_TASK_NAMES:-}"

[[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPUS must be positive" >&2; exit 2; }
[[ "${TASK_SHARD_RANK}" =~ ^[0-9]+$ ]] || { echo "TASK_SHARD_RANK must be non-negative" >&2; exit 2; }
[[ "${TASK_SHARD_COUNT}" =~ ^[1-9][0-9]*$ ]] || { echo "TASK_SHARD_COUNT must be positive" >&2; exit 2; }
(( TASK_SHARD_RANK < TASK_SHARD_COUNT )) || { echo "invalid task shard" >&2; exit 2; }
[[ "${SKIP_COMPLETED_TASKS}" == false || "${SKIP_COMPLETED_TASKS}" == true ]] || {
  echo "SKIP_COMPLETED_TASKS must be true or false" >&2
  exit 2
}

case "${TASK_CONFIG}" in
  demo_clean) RESULT_SUFFIX=clean ;;
  demo_randomized) RESULT_SUFFIX=random ;;
  *) RESULT_SUFFIX=result ;;
esac

: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT to your RoboTwin checkout}"

# The 50 standard RoboTwin tasks (matches ROBOTWIN_ALL_TASKS in
# training/dataset_action_robotwin.py).
ALL_TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size
  click_alarmclock click_bell dump_bin_bigbin grab_roller handover_block
  handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad
  move_playingcard_away move_stapler_pad open_laptop open_microwave
  pick_diverse_bottles pick_dual_bottles place_a2b_left place_a2b_right
  place_bread_basket place_bread_skillet place_burger_fries place_can_basket
  place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup
  place_fan place_mouse_pad place_object_basket place_object_scale
  place_object_stand place_phone_stand place_shoe press_stapler
  put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object shake_bottle
  shake_bottle_horizontally stack_blocks_three stack_blocks_two
  stack_bowls_three stack_bowls_two stamp_seal turn_switch
)
TASKS=("${ALL_TASKS[@]}")
if [[ -n "${EVAL_TASK_NAMES}" ]]; then
  read -r -a requested_tasks <<< "${EVAL_TASK_NAMES}"
  TASKS=()
  for requested in "${requested_tasks[@]}"; do
    [[ "${requested}" =~ ^[a-z0-9_]+$ ]] || {
      echo "invalid task name: ${requested}" >&2
      exit 2
    }
    found=false
    for canonical in "${ALL_TASKS[@]}"; do
      if [[ "${requested}" == "${canonical}" ]]; then
        found=true
        break
      fi
    done
    [[ "${found}" == true ]] || {
      echo "task is not in the canonical RoboTwin-50 list: ${requested}" >&2
      exit 2
    }
    TASKS+=("${requested}")
  done
  [[ "${#TASKS[@]}" -gt 0 ]] || {
    echo "EVAL_TASK_NAMES selected no tasks" >&2
    exit 2
  }
fi

echo "Evaluating ${#TASKS[@]} task(s), shard ${TASK_SHARD_RANK}/${TASK_SHARD_COUNT} | config=${TASK_CONFIG} seed=${SEED} gpus=${NUM_GPUS}"

launched=0
EVAL_STATUS=0
for i in "${!TASKS[@]}"; do
  (( i % TASK_SHARD_COUNT == TASK_SHARD_RANK )) || continue
  task_output=""
  if [[ -n "${EVAL_OUTPUT_ROOT}" ]]; then
    task_output="${EVAL_OUTPUT_ROOT}/${TASKS[$i]}"
  fi
  result_file="${task_output}/_result_${RESULT_SUFFIX}.txt"
  if [[ "${SKIP_COMPLETED_TASKS}" == true && -n "${task_output}" && -s "${result_file}" ]] && \
     grep -Eq '^[[:space:]]*(0([.][0-9]+)?|1([.]0+)?)[[:space:]]*$' "${result_file}"; then
    echo "Skipping completed task: ${TASKS[$i]} (${result_file})"
    continue
  fi
  gpu=$(( launched % NUM_GPUS ))
  port=$(( PORT_BASE + gpu ))
  SERVER_PORT="${port}" EVAL_OUTPUT_DIR="${task_output}" bash "${SCRIPT_DIR}/eval.sh" \
    "${TASKS[$i]}" "${TASK_CONFIG}" "${SEED}" "${gpu}" &
  launched=$((launched + 1))
  # Keep at most NUM_GPUS tasks in flight (one per GPU / server).
  while (( $(jobs -rp | wc -l) >= NUM_GPUS )); do
    wait -n || EVAL_STATUS=1
  done
done
wait || EVAL_STATUS=1

echo "Done. Results: ${EVAL_OUTPUT_ROOT:-${ROBOTWIN_ROOT}/eval_result/<task>/${POLICY_NAME:-flowwam}/${TASK_CONFIG}/}"
exit "${EVAL_STATUS}"

