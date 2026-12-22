import argparse
from datetime import datetime, timezone
import hashlib
import json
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

from data_loading import (
    get_exoplanet_variable_spec, load_exoplanet_variable,
)
from estimators import ESTIMATOR_NAMES, GM_N_INIT
from parameter_grids import (
    get_grid_sha256, get_grid_tags, get_param_grids,
)
from real_data_analysis import REPETITION_INDEX_NAME, repeat_exps
from result_files import (
    BEST_CV_SCORES_FILENAME, CV_AVG_IN_SUPP_RATIOS_FILENAME,
    PARAMETER_GRID_FILENAME, RUN_METADATA_FILENAME,
    TEST_IN_SUPP_RATIO_FILENAME, TEST_SCORES_FILENAME,
    get_best_params_filename,
)


DATASET = "exoplanet"
VARIABLE = "radius"
DATA_SNAPSHOT_FILENAME = "exoplanet_radius_2026-12-14.csv"
DEFAULT_GRID_TAG = "kde-without-exponential"
N_REPS = 50
N_FOLDS = 10
TEST_RATIO = 0.2
RANDOM_SEED = 910
N_JOBS = -1


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated train/test density-estimation experiments on the "
            f"{DATASET} {VARIABLE} data for one parameter grid."
        )
    )
    parser.add_argument(
        "--grid-tag", choices=get_grid_tags(VARIABLE), default=DEFAULT_GRID_TAG,
        help="Registered parameter grid to use (default: %(default)s).",
    )
    args = parser.parse_args()
    try:
        run(args.grid_tag)
    except FileExistsError as error:
        raise SystemExit(str(error)) from error


def run(grid_tag):
    data_path = REPO_ROOT / "data" / DATASET / DATA_SNAPSHOT_FILENAME
    result_dir = (
        REPO_ROOT / "results" / DATASET / VARIABLE / grid_tag
    )
    _prepare_result_dir(result_dir)

    print(
        f"Starting {N_REPS} repeated train/test split experiments "
        f"for {DATASET!r}, variable {VARIABLE!r}, "
        f"using grid {grid_tag!r}.",
        flush=True,
    )

    X, data_metadata, data_sha256 = load_exoplanet_variable(
        data_path, VARIABLE,
    )
    param_grids = get_param_grids(VARIABLE, grid_tag)
    _validate_param_grid_methods(param_grids)
    methods = list(param_grids)

    started_at = _utc_timestamp()
    start_time = time.perf_counter()
    temporary_result_dir = Path(
        tempfile.mkdtemp(
            dir=result_dir.parent, prefix=f".{grid_tag}.",
        )
    )
    try:
        parameter_grid_path = (
            temporary_result_dir / PARAMETER_GRID_FILENAME
        )
        _write_json(parameter_grid_path, param_grids)

        repeat_exps(
            X, param_grids, n_reps=N_REPS, n_folds=N_FOLDS,
            test_ratio=TEST_RATIO, random_seed=RANDOM_SEED, n_jobs=N_JOBS,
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

        variable_spec = get_exoplanet_variable_spec(VARIABLE)
        parameter_grid_sha256 = get_grid_sha256(param_grids)
        run_metadata = {
            "dataset": DATASET,
            "variable": VARIABLE,
            "source_column": variable_spec["source_column"],
            "transform": variable_spec["transform"],
            "analysis_scale": variable_spec["analysis_scale"],
            "parameter_grid": {
                "tag": grid_tag,
                "sha256": parameter_grid_sha256,
                "values": param_grids,
            },
            "data_snapshot": data_path.name,
            "data_snapshot_sha256": data_sha256,
            "data_source": data_metadata["source"],
            "data_source_doi": data_metadata["doi"],
            "data_source_accessed_at": data_metadata["accessed_at"],
            "data_snapshot_row_count": data_metadata["row_count"],
            "n_observations": int(X.size),
            "methods": methods,
            "estimator_settings": {
                "gm": {
                    "n_init": GM_N_INIT,
                },
            },
            "fit_outcomes": fit_outcomes,
            "n_reps": N_REPS,
            "n_folds": N_FOLDS,
            "test_ratio": TEST_RATIO,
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
        f"Completed {N_REPS} repetitions for {grid_tag!r} in "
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
        TEST_SCORES_FILENAME: methods,
        BEST_CV_SCORES_FILENAME: methods,
        CV_AVG_IN_SUPP_RATIOS_FILENAME: methods,
        TEST_IN_SUPP_RATIO_FILENAME: ["test_in_supp_ratio"],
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
    test_scores = pd.read_csv(
        result_dir / TEST_SCORES_FILENAME,
        index_col=REPETITION_INDEX_NAME,
    )

    fit_outcomes = {}
    for method in methods:
        successful_repetitions = int(test_scores[method].notna().sum())
        failed_repetitions = int(test_scores[method].isna().sum())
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
        "Warning: some repetitions produced no valid test score "
        f"({details}). See {RUN_METADATA_FILENAME} for details.",
        flush=True,
    )


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
