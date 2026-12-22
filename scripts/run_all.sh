#!/usr/bin/env bash

set -euo pipefail


SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python}"

EXOPLANET_WORKFLOW="${SCRIPT_DIR}/run_exoplanet.sh"
LOGNORMAL_MIXT_WORKFLOW="${SCRIPT_DIR}/run_lognormal_mixt.sh"

DATA_SNAPSHOT="${REPO_ROOT}/data/exoplanet/exoplanet_radius_2026-12-14.csv"
DATA_METADATA="${DATA_SNAPSHOT%.csv}.metadata.json"

RESULT_DIRS=(
    "${REPO_ROOT}/results/exoplanet/radius/kde-without-exponential"
    "${REPO_ROOT}/results/lognormal_mixt/n200"
    "${REPO_ROOT}/results/lognormal_mixt/n500"
    "${REPO_ROOT}/results/lognormal_mixt/n1000"
    "${REPO_ROOT}/results/lognormal_mixt/n2000"
)


run_workflow() {
    local description="$1"
    local workflow="$2"

    printf '\n==> %s\n' "${description}"
    "${workflow}"
}


if ! command -v "${PYTHON_EXECUTABLE}" >/dev/null 2>&1; then
    printf 'Error: Python executable not found: %s\n' "${PYTHON_EXECUTABLE}" >&2
    printf 'Activate the project environment or set PYTHON_EXECUTABLE.\n' >&2
    exit 1
fi

for workflow in "${EXOPLANET_WORKFLOW}" "${LOGNORMAL_MIXT_WORKFLOW}"; do
    if [[ ! -x "${workflow}" ]]; then
        printf 'Error: workflow script is missing or not executable: %s\n' \
            "${workflow}" >&2
        exit 1
    fi
done

if [[ ! -f "${DATA_SNAPSHOT}" || ! -f "${DATA_METADATA}" ]]; then
    printf 'Error: the exoplanet data snapshot or its metadata is missing.\n' >&2
    printf 'Expected data: %s\n' "${DATA_SNAPSHOT}" >&2
    printf 'Expected metadata: %s\n' "${DATA_METADATA}" >&2
    printf 'Restore the expected dated snapshot before running this workflow.\n' \
        >&2
    exit 1
fi

existing_result_dirs=()
for result_dir in "${RESULT_DIRS[@]}"; do
    if [[ -e "${result_dir}" ]]; then
        existing_result_dirs+=("${result_dir}")
    fi
done

if (( ${#existing_result_dirs[@]} > 0 )); then
    printf 'Error: experiment results already exist:\n' >&2
    for result_dir in "${existing_result_dirs[@]}"; do
        printf '  %s\n' "${result_dir}" >&2
    done
    printf 'Remove these workflow-specific directories before rerunning.\n' \
        >&2
    exit 1
fi

export PYTHON_EXECUTABLE

cd "${REPO_ROOT}"

printf 'Starting all experiment workflows.\n'
printf 'Python executable: %s\n' "${PYTHON_EXECUTABLE}"

run_workflow \
    'Running the complete lognormal-mixture experiment workflow' \
    "${LOGNORMAL_MIXT_WORKFLOW}"

run_workflow \
    'Running the complete exoplanet experiment workflow' \
    "${EXOPLANET_WORKFLOW}"

printf '\nAll experiment workflows completed successfully.\n'
