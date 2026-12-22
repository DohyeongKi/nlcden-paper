#!/usr/bin/env bash

set -euo pipefail


SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python}"

DATA_SNAPSHOT_FILENAME="exoplanet_radius_2026-12-14.csv"
DENSITY_PLOT_FILENAME="density_plot_split.pdf"
RANK_PLOT_FILENAME="rank_plot.pdf"

DATA_SNAPSHOT="${REPO_ROOT}/data/exoplanet/${DATA_SNAPSHOT_FILENAME}"
DATA_METADATA="${DATA_SNAPSHOT%.csv}.metadata.json"
RESULT_DIR="${REPO_ROOT}/results/exoplanet/radius/kde-without-exponential"
DENSITY_PLOT_DIR="${REPO_ROOT}/plots/exoplanet/radius/kde-with-exponential"
RANK_PLOT_DIR="${REPO_ROOT}/plots/exoplanet/radius/kde-without-exponential"
DENSITY_PLOT_PATH="${DENSITY_PLOT_DIR}/${DENSITY_PLOT_FILENAME}"
RANK_PLOT_PATH="${RANK_PLOT_DIR}/${RANK_PLOT_FILENAME}"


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

if [[ ! -f "${DATA_SNAPSHOT}" || ! -f "${DATA_METADATA}" ]]; then
    printf 'Error: the exoplanet data snapshot or its metadata is missing.\n' >&2
    printf 'Expected data: %s\n' "${DATA_SNAPSHOT}" >&2
    printf 'Expected metadata: %s\n' "${DATA_METADATA}" >&2
    printf 'Restore the expected dated snapshot before running this workflow.\n' \
        >&2
    exit 1
fi

if [[ -e "${RESULT_DIR}" ]]; then
    printf 'Error: repeated-experiment results already exist: %s\n' \
        "${RESULT_DIR}" >&2
    printf 'Remove this grid-specific directory before rerunning.\n' \
        >&2
    exit 1
fi

cd "${REPO_ROOT}"

printf 'Starting the complete exoplanet experiment workflow.\n'
printf 'Python executable: %s\n' "${PYTHON_EXECUTABLE}"
printf 'Data snapshot: %s\n' "${DATA_SNAPSHOT}"

run_stage \
    'Fitting densities to full data and generating the density plot' \
    "${PYTHON_EXECUTABLE}" src/exoplanet/density_plot.py \
    --grid-tag kde-with-exponential

run_stage \
    'Running repeated train/test split experiments' \
    "${PYTHON_EXECUTABLE}" src/exoplanet/repeated_experiment.py \
    --grid-tag kde-without-exponential

run_stage \
    'Generating the rank plot from repeated experiment results' \
    "${PYTHON_EXECUTABLE}" src/exoplanet/rank_plot.py \
    --grid-tag kde-without-exponential

printf '\nExoplanet experiment workflow completed successfully.\n'
printf 'Density plot: %s\n' "${DENSITY_PLOT_PATH}"
printf 'Repeated results: %s\n' "${RESULT_DIR}"
printf 'Rank plot: %s\n' "${RANK_PLOT_PATH}"
