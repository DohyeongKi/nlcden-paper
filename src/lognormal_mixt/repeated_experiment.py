import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
from pathlib import Path
import shutil
import sys
import tempfile
import time

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "src" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from density import (
    Density, EVALUATION_INTERVAL,
    MIXTURE_LOG_MEANS, MIXTURE_LOG_STANDARD_DEVIATIONS,
    MIXTURE_SHIFTS, MIXTURE_WEIGHTS, N_COMPONENTS,
)
from estimators import ESTIMATOR_NAMES, GM_N_INIT
from parameter_grids import get_grid_sha256, get_param_grids
from result_files import (
    BEST_CV_SCORES_FILENAME,
    CV_AVG_IN_SUPP_RATIOS_FILENAME,
    PARAMETER_GRID_FILENAME,
    RUN_METADATA_FILENAME,
    SQUARED_HELLINGER_DISTANCES_FILENAME,
    get_best_params_filename,
)
from simulation import (
    REPETITION_INDEX_NAME, SQUARED_HELLINGER_INTEGRATION_RULE,
    repeat_exps,
)


DATASET = "lognormal_mixt"
N_SAMPLES = 2000
N_REPS = 50
N_FOLDS = 10
N_EVALS = 10_000
RANDOM_SEED = 910
N_JOBS = -1


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated lognormal-mixture density-estimation experiments."
        )
    )
    parser.add_argument(
        "--n-samples", type=int, default=N_SAMPLES,
        help="Number of observations per repetition (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.n_samples < N_FOLDS:
        parser.error(f"--n-samples must be at least {N_FOLDS}.")
    try:
        run(args.n_samples)
    except FileExistsError as error:
        raise SystemExit(str(error)) from error


def run(n_samples):
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral):
        raise TypeError(
            f"n_samples must be an integer; received {n_samples!r}."
        )
    if n_samples < N_FOLDS:
        raise ValueError(
            f"n_samples must be at least {N_FOLDS}; received {n_samples}."
        )
    n_samples = int(n_samples)

    result_dir = REPO_ROOT / "results" / DATASET / f"n{n_samples}"
    _prepare_result_dir(result_dir)

    print(
        f"Starting {N_REPS} repeated density-estimation experiments for "
        f"{DATASET!r} with n_samples={n_samples}.",
        flush=True,
    )

    param_grids = get_param_grids()
    _validate_param_grid_methods(param_grids)
    methods = list(param_grids)
    true_density = Density()
    started_at = _utc_timestamp()
    start_time = time.perf_counter()
    temporary_result_dir = Path(
        tempfile.mkdtemp(
            dir=result_dir.parent, prefix=f".n{n_samples}.",
        )
    )
    try:
        parameter_grid_path = (
            temporary_result_dir / PARAMETER_GRID_FILENAME
        )
        _write_json(parameter_grid_path, param_grids)

        repeat_exps(
            true_density, n_samples, param_grids,
            n_reps=N_REPS, n_folds=N_FOLDS, n_evals=N_EVALS,
            random_seed=RANDOM_SEED, n_jobs=N_JOBS,
            path_to_results=temporary_result_dir,
        )

        result_filenames = _validate_result_files(
            temporary_result_dir, param_grids,
        )
        fit_outcomes = _summarize_fit_outcomes(
            temporary_result_dir, methods,
        )
        checksummed_filenames = (
            PARAMETER_GRID_FILENAME, *result_filenames,
        )
        result_file_sha256 = {
            filename: _file_sha256(temporary_result_dir / filename)
            for filename in checksummed_filenames
        }

        analysis_elapsed_seconds = time.perf_counter() - start_time
        completed_at = _utc_timestamp()
        parameter_grid_sha256 = get_grid_sha256(param_grids)
        run_metadata = {
            "dataset": DATASET,
            "data_generation": {
                "distribution": "shifted_lognormal_mixture",
                "n_components": int(N_COMPONENTS),
                "mixture_weights": MIXTURE_WEIGHTS.tolist(),
                "shifts": MIXTURE_SHIFTS.tolist(),
                "log_means": MIXTURE_LOG_MEANS.tolist(),
                "log_standard_deviations": (
                    MIXTURE_LOG_STANDARD_DEVIATIONS.tolist()
                ),
            },
            "parameter_grid": {
                "sha256": parameter_grid_sha256,
                "values": param_grids,
            },
            "n_samples": n_samples,
            "methods": methods,
            "estimator_settings": {
                "gm": {
                    "n_init": GM_N_INIT,
                },
            },
            "fit_outcomes": fit_outcomes,
            "n_reps": N_REPS,
            "n_folds": N_FOLDS,
            "n_evals": N_EVALS,
            "evaluation_interval": list(EVALUATION_INTERVAL),
            "squared_hellinger_integration_rule": (
                SQUARED_HELLINGER_INTEGRATION_RULE
            ),
            "random_seed": RANDOM_SEED,
            "repetition_seed_rule": "random_seed + rep_idx",
            "n_jobs": N_JOBS,
            "started_at": started_at,
            "completed_at": completed_at,
            "analysis_elapsed_seconds": analysis_elapsed_seconds,
            "result_file_sha256": result_file_sha256,
        }
        _write_json(
            temporary_result_dir / RUN_METADATA_FILENAME,
            run_metadata,
        )

        if result_dir.exists():
            raise FileExistsError(
                "Refusing to overwrite an existing experiment directory: "
                f"{result_dir}"
            )
        temporary_result_dir.rename(result_dir)
    finally:
        shutil.rmtree(temporary_result_dir, ignore_errors=True)

    print(
        f"Completed {N_REPS} repetitions with n_samples={n_samples} in "
        f"{analysis_elapsed_seconds:.2f} seconds."
    )
    _print_fit_failure_warning(fit_outcomes)
    print(f"Results saved to {result_dir}")
    return result_dir


def _prepare_result_dir(result_dir):
    if result_dir.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing experiment directory: "
            f"{result_dir}"
        )
    result_dir.parent.mkdir(parents=True, exist_ok=True)


def _validate_param_grid_methods(param_grids):
    expected_methods = set(ESTIMATOR_NAMES)
    actual_methods = set(param_grids)
    if actual_methods != expected_methods:
        missing = sorted(expected_methods - actual_methods)
        unexpected = sorted(actual_methods - expected_methods)
        raise RuntimeError(
            "Unexpected parameter-grid methods: "
            f"missing={missing}, unexpected={unexpected}."
        )


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            value, file, indent=2, sort_keys=True, allow_nan=False,
        )
        file.write("\n")


def _utc_timestamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_result_files(result_dir, param_grids):
    methods = list(param_grids)
    expected_index = list(range(N_REPS))
    expected_columns = {
        SQUARED_HELLINGER_DISTANCES_FILENAME: methods,
        BEST_CV_SCORES_FILENAME: methods,
        CV_AVG_IN_SUPP_RATIOS_FILENAME: methods,
        **{
            get_best_params_filename(method): sorted(param_grids[method])
            for method in methods
        },
    }

    actual_filenames = {
        path.name for path in result_dir.glob("*.csv")
    }
    expected_filenames = set(expected_columns)
    if actual_filenames != expected_filenames:
        missing = sorted(expected_filenames - actual_filenames)
        unexpected = sorted(actual_filenames - expected_filenames)
        raise RuntimeError(
            "Unexpected repeated-experiment result files: "
            f"missing={missing}, unexpected={unexpected}."
        )

    for filename, columns in expected_columns.items():
        path = result_dir / filename
        if path.stat().st_size == 0:
            raise RuntimeError(f"Result file is empty: {path}")

        try:
            frame = pd.read_csv(path, index_col=REPETITION_INDEX_NAME)
        except ValueError as error:
            raise RuntimeError(
                f"Result file does not contain the required "
                f"{REPETITION_INDEX_NAME!r} index: {path}"
            ) from error
        if len(frame) != N_REPS:
            raise RuntimeError(
                f"Unexpected row count in {path}: expected {N_REPS}, "
                f"received {len(frame)}."
            )
        if frame.index.tolist() != expected_index:
            raise RuntimeError(
                f"Unexpected repetition index in {path}: expected "
                f"{expected_index}, received {frame.index.tolist()}."
            )
        if frame.columns.tolist() != columns:
            raise RuntimeError(
                f"Unexpected columns in {path}: expected {columns}, "
                f"received {frame.columns.tolist()}."
            )
    return tuple(sorted(expected_columns))


def _summarize_fit_outcomes(result_dir, methods):
    squared_hellingers = pd.read_csv(
        result_dir / SQUARED_HELLINGER_DISTANCES_FILENAME,
        index_col=REPETITION_INDEX_NAME,
    )

    fit_outcomes = {}
    for method in methods:
        successful_repetitions = int(squared_hellingers[method].notna().sum())
        failed_repetitions = int(squared_hellingers[method].isna().sum())
        fit_outcomes[method] = {
            "successful_repetitions": successful_repetitions,
            "failed_repetitions": failed_repetitions,
        }

    return fit_outcomes


def _print_fit_failure_warning(fit_outcomes):
    failure_counts = {
        method: outcome["failed_repetitions"]
        for method, outcome in fit_outcomes.items()
        if outcome["failed_repetitions"] > 0
    }
    if not failure_counts:
        return

    details = ", ".join(
        f"{method.upper()}: {count}"
        for method, count in failure_counts.items()
    )
    print(
        "Warning: some repetitions produced no valid squared Hellinger "
        f"distance ({details}). See {RUN_METADATA_FILENAME} for details.",
        flush=True,
    )


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
