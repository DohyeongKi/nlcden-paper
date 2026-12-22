#!/usr/bin/env bash

set -euo pipefail


SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python}"

DENSITY_N_SAMPLES=500
SAMPLE_SIZES=(200 500 1000 2000)

RESULT_ROOT="${REPO_ROOT}/results/lognormal_mixt"
PLOT_ROOT="${REPO_ROOT}/plots/lognormal_mixt"
DENSITY_PLOT_PATH="${PLOT_ROOT}/n${DENSITY_N_SAMPLES}_density_plot_split.pdf"

RANK_SAMPLE_SIZE_TAG=""
for n_samples in "${SAMPLE_SIZES[@]}"; do
    if [[ -n "${RANK_SAMPLE_SIZE_TAG}" ]]; then
        RANK_SAMPLE_SIZE_TAG+="_"
    fi
    RANK_SAMPLE_SIZE_TAG+="n${n_samples}"
done
RANK_PLOT_PATH="${PLOT_ROOT}/${RANK_SAMPLE_SIZE_TAG}_rank_plot.pdf"


run_stage() {
    local description="$1"
    shift

    printf '\n==> %s\n' "${description}"
    "$@"
}


if ! command -v "${PYTHON_EXECUTABLE}" >/dev/null 2>&1; then
    printf 'Error: Python executable not found: %s\n' "${PYTHON_EXECUTABLE}" >&2
    printf 'Activate the project environment or set PYTHON_EXECUTABLE.\n' >&2
    exit 1
fi

existing_result_dirs=()
for n_samples in "${SAMPLE_SIZES[@]}"; do
    result_dir="${RESULT_ROOT}/n${n_samples}"
    if [[ -e "${result_dir}" ]]; then
        existing_result_dirs+=("${result_dir}")
    fi
done

if (( ${#existing_result_dirs[@]} > 0 )); then
    printf 'Error: repeated-experiment results already exist:\n' >&2
    for result_dir in "${existing_result_dirs[@]}"; do
        printf '  %s\n' "${result_dir}" >&2
    done
    printf 'Remove these sample-size-specific directories before rerunning.\n' \
        >&2
    exit 1
fi

cd "${REPO_ROOT}"

printf 'Starting the complete lognormal-mixture experiment workflow.\n'
printf 'Python executable: %s\n' "${PYTHON_EXECUTABLE}"
printf 'Density-plot sample size: %s\n' "${DENSITY_N_SAMPLES}"
printf 'Repeated-experiment sample sizes: %s\n' "${SAMPLE_SIZES[*]}"

run_stage \
    "Running the single-repetition analysis with n = ${DENSITY_N_SAMPLES} and generating the density plot" \
    "${PYTHON_EXECUTABLE}" src/lognormal_mixt/density_plot.py \
    --n-samples "${DENSITY_N_SAMPLES}"

for n_samples in "${SAMPLE_SIZES[@]}"; do
    run_stage \
        "Running repeated density-estimation experiments with n = ${n_samples}" \
        "${PYTHON_EXECUTABLE}" src/lognormal_mixt/repeated_experiment.py \
        --n-samples "${n_samples}"
done

run_stage \
    'Generating the rank plot from repeated experiment results' \
    "${PYTHON_EXECUTABLE}" src/lognormal_mixt/rank_plot.py \
    --sample-sizes "${SAMPLE_SIZES[@]}"

printf '\nLognormal-mixture experiment workflow completed successfully.\n'
printf 'Density plot: %s\n' "${DENSITY_PLOT_PATH}"
printf 'Repeated results:\n'
for n_samples in "${SAMPLE_SIZES[@]}"; do
    printf '  %s\n' "${RESULT_ROOT}/n${n_samples}"
done
printf 'Rank plot: %s\n' "${RANK_PLOT_PATH}"
