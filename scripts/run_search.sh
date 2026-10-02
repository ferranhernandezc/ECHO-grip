#!/usr/bin/env bash
set -euo pipefail

GPU_LIST="0,1,2,3"
OUTDIR="./results"
DEFAULT_MODELS=(adgn_gp gcn_gp gin_gp gps_gp graphcon_gp drew_gp)
K=2
TASK="ecc-trip"
MODELS=()

usage() {
	cat <<'EOF'
Usage: run_search.sh [--task TASK] [--k K] [--models MODEL ...]

Examples:
  ./run_search.sh
  ./run_search.sh --k 4
  ./run_search.sh --task charge-trip --k 3 --models gcn2
  ./run_search.sh --models gcn gin_gp
  ./run_search.sh --k 6 --models gcn graphcon
EOF
}

normalize_model_name() {
	local model="$1"
	if [[ "${model}" != *_gp ]]; then
		model="${model}_gp"
	fi
	printf '%s\n' "${model}"
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--task)
			if [[ $# -lt 2 ]]; then
				echo "Missing value for --task" >&2
				exit 1
			fi
			TASK="$2"
			shift 2
			;;
		--task=*)
			TASK="${1#*=}"
			shift
			;;
		--k)
			if [[ $# -lt 2 ]]; then
				echo "Missing value for --k" >&2
				exit 1
			fi
			K="$2"
			shift 2
			;;
		--k=*)
			K="${1#*=}"
			shift
			;;
		--models)
			shift
			while [[ $# -gt 0 && "$1" != --* ]]; do
				MODELS+=("$1")
				shift
			done
			;;
		--models=*)
			IFS=',' read -r -a MODELS <<< "${1#*=}"
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			MODELS+=("$1")
			shift
			;;
	esac
done

if [[ ${#MODELS[@]} -eq 0 ]]; then
	MODELS=("${DEFAULT_MODELS[@]}")
fi

NORMALIZED_MODELS=()
for model in "${MODELS[@]}"; do
	NORMALIZED_MODELS+=("$(normalize_model_name "${model}")")
done

MODELS=("${NORMALIZED_MODELS[@]}")

SCHEDULER_ARGS=(--scheduler none)
N_SAMPLES_ARGS=(--n_samples 32)
NUM_GPUS_ARGS=(--num_gpus=4)
OUTPUT_DIR_ARGS=(--output_dir "${OUTDIR}")
EPOCHS_ARGS=(--max_epochs 250)
LOGGER_ARGS=(--logger wandb)
DATA_ROOT_ARGS=(--data_root ./data)

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TASK_ALIAS="${TASK}-k${K}"
TARGET_DIR="${PROJECT_ROOT}/search-space/${TASK}/range_${K}"
LINK_DIR="${PROJECT_ROOT}/search-space/${TASK_ALIAS}"

cleanup() {
	if [[ -L "${LINK_DIR}" ]]; then
		rm "${LINK_DIR}"
	fi
}
trap cleanup EXIT

if [[ ! -d "${TARGET_DIR}" ]]; then
	echo "Unknown ${TASK} range: ${K}" >&2
	exit 1
fi

ln -sfn "${TARGET_DIR}" "${LINK_DIR}"

# this will run a bayesian hyperparameter search for the diameter task 
# downlad data first. note: in case of DRew, specify k parametrers. check download-all.py for more details
cd "${SCRIPT_DIR}"
python download-all.py --root ./data --task "${TASK}"

python search.py \
	--models "${MODELS[@]}" \
	"${LOGGER_ARGS[@]}" \
	"${SCHEDULER_ARGS[@]}" \
	"${N_SAMPLES_ARGS[@]}" \
	"${NUM_GPUS_ARGS[@]}" \
	"${OUTPUT_DIR_ARGS[@]}" \
	"${EPOCHS_ARGS[@]}" \
	"${DATA_ROOT_ARGS[@]}" \
	--tasks "${TASK_ALIAS}"
