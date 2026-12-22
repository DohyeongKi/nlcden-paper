import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "src" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from parameter_grids import get_grid_sha256, get_grid_tags
from real_data_analysis import REPETITION_INDEX_NAME
from result_files import (
    PARAMETER_GRID_FILENAME, RUN_METADATA_FILENAME,
    TEST_SCORES_FILENAME,
)


DATASET = "exoplanet"
VARIABLE = "radius"
DEFAULT_GRID_TAG = "kde-without-exponential"

ALL_METHODS = ("nlc", "tv", "gm", "lc", "kde")
FIGURE_SIZE = (2.5, 2.5)
FONT_SIZE = 8
X_TICKS = tuple(range(1, len(ALL_METHODS) + 1))
LEGEND_LOCATION = "lower right"

RANK_METHOD = "average"
RANK_ASCENDING = False
RANK_NA_OPTION = "bottom"

RANK_PLOT_FILENAME = "rank_plot.pdf"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Load repeated train/test density-estimation results for the "
            f"{DATASET} {VARIABLE} data and save the empirical rank plot."
        )
    )
    parser.add_argument(
        "--grid-tag", choices=get_grid_tags(VARIABLE), default=DEFAULT_GRID_TAG,
        help="Registered parameter grid to use (default: %(default)s).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display the figure after saving it.",
    )
    args = parser.parse_args()
    run(args.grid_tag, show=args.show)


def run(grid_tag, *, show=False):
    result_dir = REPO_ROOT / "results" / DATASET / VARIABLE / grid_tag
    plot_path = (
        REPO_ROOT / "plots" / DATASET / VARIABLE / grid_tag
        / RANK_PLOT_FILENAME
    )

    print(
        "Starting rank-plot generation from repeated-experiment results for "
        f"{DATASET!r}, variable {VARIABLE!r}, using grid {grid_tag!r}.",
        flush=True,
    )

    (
        test_scores, run_metadata, param_grids, source_file_sha256,
    ) = _load_and_validate_results(result_dir, grid_tag)
    ranks = _compute_ranks(test_scores)
    fig = _make_figure(ranks)
    try:
        metadata = _build_plot_metadata(
            result_dir=result_dir,
            run_metadata=run_metadata,
            param_grids=param_grids,
            source_file_sha256=source_file_sha256,
            plot_path=plot_path,
        )
        metadata_path = _save_figure_and_metadata(fig, plot_path, metadata)
        if show:
            plt.show()
    finally:
        plt.close(fig)

    print(f"Plot saved to {plot_path}")
    print(f"Metadata saved to {metadata_path}")
    return plot_path


def _load_and_validate_results(result_dir, grid_tag):
    if not result_dir.is_dir():
        raise FileNotFoundError(
            f"Repeated-experiment result directory does not exist: {result_dir}"
        )

    run_metadata_path = result_dir / RUN_METADATA_FILENAME
    parameter_grid_path = result_dir / PARAMETER_GRID_FILENAME
    test_scores_path = result_dir / TEST_SCORES_FILENAME
    for path in (run_metadata_path, parameter_grid_path, test_scores_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required result file does not exist: {path}")

    with run_metadata_path.open(encoding="utf-8") as file:
        run_metadata = json.load(file)

    expected_metadata = {
        "dataset": DATASET,
        "variable": VARIABLE,
    }
    for field, expected_value in expected_metadata.items():
        actual_value = run_metadata.get(field)
        if actual_value != expected_value:
            raise ValueError(
                f"Unexpected {field!r} in {run_metadata_path}: expected "
                f"{expected_value!r}, received {actual_value!r}."
            )

    parameter_grid_metadata = run_metadata.get("parameter_grid")
    if not isinstance(parameter_grid_metadata, dict):
        raise ValueError(
            f"Missing parameter-grid metadata in {run_metadata_path}."
        )

    actual_grid_tag = parameter_grid_metadata.get("tag")
    if actual_grid_tag != grid_tag:
        raise ValueError(
            f"Unexpected parameter-grid tag in {run_metadata_path}: "
            f"expected {grid_tag!r}, received {actual_grid_tag!r}."
        )

    embedded_param_grids = parameter_grid_metadata.get("values")
    if not isinstance(embedded_param_grids, dict):
        raise ValueError(
            f"Missing parameter-grid values in {run_metadata_path}."
        )

    expected_grid_sha256 = parameter_grid_metadata.get("sha256")
    if not isinstance(expected_grid_sha256, str):
        raise ValueError(
            f"Missing parameter-grid hash in {run_metadata_path}."
        )

    embedded_grid_sha256 = get_grid_sha256(embedded_param_grids)
    if embedded_grid_sha256 != expected_grid_sha256:
        raise ValueError(
            f"Embedded parameter-grid hash mismatch in {run_metadata_path}: "
            f"expected {expected_grid_sha256}, received "
            f"{embedded_grid_sha256}."
        )

    n_reps = run_metadata.get("n_reps")
    if isinstance(n_reps, bool) or not isinstance(n_reps, int) or n_reps <= 0:
        raise ValueError(
            f"Invalid repetition count in {run_metadata_path}: {n_reps!r}."
        )

    methods = run_metadata.get("methods")
    if (
        not isinstance(methods, list)
        or len(methods) != len(ALL_METHODS)
        or len(set(methods)) != len(methods)
        or set(methods) != set(ALL_METHODS)
    ):
        raise ValueError(
            f"Unexpected methods in {run_metadata_path}: expected exactly "
            f"{list(ALL_METHODS)!r}, received {methods!r}."
        )

    expected_file_sha256 = run_metadata.get("result_file_sha256")
    if not isinstance(expected_file_sha256, dict):
        raise ValueError(
            f"Missing result-file checksums in {run_metadata_path}."
        )

    source_file_sha256 = {
        RUN_METADATA_FILENAME: _file_sha256(run_metadata_path),
    }
    for path in (parameter_grid_path, test_scores_path):
        expected_sha256 = expected_file_sha256.get(path.name)
        if not isinstance(expected_sha256, str):
            raise ValueError(
                f"Missing checksum for {path.name!r} in {run_metadata_path}."
            )

        actual_sha256 = _file_sha256(path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for {path}: expected {expected_sha256}, "
                f"received {actual_sha256}."
            )
        source_file_sha256[path.name] = actual_sha256

    with parameter_grid_path.open(encoding="utf-8") as file:
        param_grids = json.load(file)
    if param_grids != embedded_param_grids:
        raise ValueError(
            f"Parameter-grid values in {parameter_grid_path} do not match "
            f"the embedded values in {run_metadata_path}."
        )

    parameter_grid_sha256 = get_grid_sha256(param_grids)
    if parameter_grid_sha256 != expected_grid_sha256:
        raise ValueError(
            f"Parameter-grid hash mismatch for {parameter_grid_path}: expected "
            f"{expected_grid_sha256}, received {parameter_grid_sha256}."
        )

    try:
        test_scores = pd.read_csv(
            test_scores_path, index_col=REPETITION_INDEX_NAME,
        )
    except ValueError as error:
        raise ValueError(
            f"{test_scores_path} does not contain the required "
            f"{REPETITION_INDEX_NAME!r} index."
        ) from error

    expected_index = list(range(n_reps))
    if len(test_scores) != n_reps:
        raise ValueError(
            f"Unexpected row count in {test_scores_path}: expected {n_reps}, "
            f"received {len(test_scores)}."
        )
    if test_scores.index.tolist() != expected_index:
        raise ValueError(
            f"Unexpected repetition index in {test_scores_path}: expected "
            f"{expected_index}, received {test_scores.index.tolist()}."
        )
    if test_scores.columns.tolist() != methods:
        raise ValueError(
            f"Unexpected columns in {test_scores_path}: expected {methods}, "
            f"received {test_scores.columns.tolist()}."
        )

    try:
        test_scores = test_scores.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Test scores in {test_scores_path} must be numeric."
        ) from error

    fit_outcomes = run_metadata.get("fit_outcomes")
    if not isinstance(fit_outcomes, dict):
        raise ValueError(f"Missing fit outcomes in {run_metadata_path}.")
    for method in methods:
        method_outcome = fit_outcomes.get(method)
        if not isinstance(method_outcome, dict):
            raise ValueError(
                f"Missing fit outcome for {method!r} in {run_metadata_path}."
            )

        successful_repetitions = method_outcome.get("successful_repetitions")
        failed_repetitions = method_outcome.get("failed_repetitions")
        if (
            isinstance(successful_repetitions, bool)
            or not isinstance(successful_repetitions, int)
            or isinstance(failed_repetitions, bool)
            or not isinstance(failed_repetitions, int)
            or successful_repetitions < 0
            or failed_repetitions < 0
            or successful_repetitions + failed_repetitions != n_reps
        ):
            raise ValueError(
                f"Invalid fit outcome for {method!r} in {run_metadata_path}: "
                f"{method_outcome!r}."
            )

        observed_failures = int(test_scores[method].isna().sum())
        if observed_failures != failed_repetitions:
            raise ValueError(
                f"Fit-outcome mismatch for {method!r}: metadata records "
                f"{failed_repetitions} failed repetitions, but "
                f"{test_scores_path} contains {observed_failures} missing "
                "scores."
            )

    all_missing = test_scores.isna().all(axis=1)
    if all_missing.any():
        rep_indices = test_scores.index[all_missing].tolist()
        raise RuntimeError(
            "No method produced a valid test score for repetitions "
            f"{rep_indices}."
        )

    return (
        test_scores.loc[:, list(ALL_METHODS)],
        run_metadata, param_grids, source_file_sha256,
    )


def _compute_ranks(test_scores):
    return test_scores.rank(
        axis=1,
        method=RANK_METHOD, ascending=RANK_ASCENDING, na_option=RANK_NA_OPTION,
    )


def _make_figure(ranks):
    rank_long = (
        ranks.rename_axis(REPETITION_INDEX_NAME)
        .reset_index()
        .melt(
            id_vars=REPETITION_INDEX_NAME, var_name="Method", value_name="Rank",
        )
    )
    rank_long["Method"] = rank_long["Method"].str.upper()

    method_labels = tuple(method.upper() for method in ALL_METHODS)
    palette = sns.color_palette("colorblind", n_colors=len(ALL_METHODS))
    method_colors = dict(zip(method_labels, palette))

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sns.ecdfplot(
        data=rank_long, x="Rank",
        hue="Method", hue_order=method_labels, palette=method_colors, ax=ax,
    )
    ax.set_xticks(X_TICKS)
    ax.set_xlabel("Rank", fontsize=FONT_SIZE)
    ax.set_ylabel("Cumulative Probability", fontsize=FONT_SIZE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE)
    sns.move_legend(
        ax, LEGEND_LOCATION, fontsize=FONT_SIZE, title_fontsize=FONT_SIZE,
    )

    fig.tight_layout()
    return fig


def _build_plot_metadata(
    *, result_dir, run_metadata, param_grids, source_file_sha256, plot_path,
):
    return {
        "dataset": DATASET,
        "methods": list(ALL_METHODS),
        "variable": VARIABLE,
        "source_column": run_metadata["source_column"],
        "transform": run_metadata["transform"],
        "analysis_scale": run_metadata["analysis_scale"],
        "data": {
            "filename": run_metadata["data_snapshot"],
            "sha256": run_metadata["data_snapshot_sha256"],
            "source": run_metadata["data_source"],
            "source_accessed_at": run_metadata["data_source_accessed_at"],
            "doi": run_metadata["data_source_doi"],
            "snapshot_row_count": run_metadata["data_snapshot_row_count"],
            "n_observations": run_metadata["n_observations"],
        },
        "parameter_grid": {
            "tag": run_metadata["parameter_grid"]["tag"],
            "sha256": run_metadata["parameter_grid"]["sha256"],
            "values": param_grids,
        },
        "source_results": {
            "directory": result_dir.relative_to(REPO_ROOT).as_posix(),
            "run_metadata": {
                "filename": RUN_METADATA_FILENAME,
                "sha256": source_file_sha256[RUN_METADATA_FILENAME],
            },
            "test_scores": {
                "filename": TEST_SCORES_FILENAME,
                "sha256": source_file_sha256[TEST_SCORES_FILENAME],
            },
            "parameter_grid": {
                "filename": PARAMETER_GRID_FILENAME,
                "sha256": source_file_sha256[PARAMETER_GRID_FILENAME],
            },
        },
        "repeated_experiment": {
            "methods": run_metadata["methods"],
            "n_reps": run_metadata["n_reps"],
            "n_folds": run_metadata["n_folds"],
            "test_ratio": run_metadata["test_ratio"],
            "random_seed": run_metadata["random_seed"],
            "repetition_seed_rule": run_metadata["repetition_seed_rule"],
            "estimator_settings": run_metadata["estimator_settings"],
            "fit_outcomes": run_metadata["fit_outcomes"],
        },
        "ranking": {
            "methods": list(ALL_METHODS),
            "higher_score_is_better": not RANK_ASCENDING,
            "tie_method": RANK_METHOD,
            "missing_score_policy": RANK_NA_OPTION,
        },
        "figure": {
            "filename": plot_path.name,
            "figure_size_inches": list(FIGURE_SIZE),
            "font_size": FONT_SIZE,
            "x_ticks": list(X_TICKS),
            "legend_location": LEGEND_LOCATION,
        },
    }


def _save_figure_and_metadata(fig, plot_path, metadata):
    metadata_path = plot_path.with_suffix(".metadata.json")
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_plot_path = None
    temporary_metadata_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=plot_path.parent,
            prefix=f".{plot_path.stem}.", suffix=".pdf", delete=False,
        ) as temporary_plot:
            temporary_plot_path = Path(temporary_plot.name)

        fig.savefig(
            temporary_plot_path, format="pdf", bbox_inches="tight",
        )

        with tempfile.NamedTemporaryFile(
            mode="w", dir=plot_path.parent,
            prefix=f".{plot_path.stem}.", suffix=".metadata.json",
            encoding="utf-8", delete=False,
        ) as temporary_metadata:
            temporary_metadata_path = Path(temporary_metadata.name)
            json.dump(
                metadata, temporary_metadata,
                indent=2, sort_keys=True, allow_nan=False,
            )
            temporary_metadata.write("\n")

        temporary_plot_path.replace(plot_path)
        temporary_metadata_path.replace(metadata_path)
    finally:
        if temporary_plot_path is not None:
            temporary_plot_path.unlink(missing_ok=True)
        if temporary_metadata_path is not None:
            temporary_metadata_path.unlink(missing_ok=True)

    return metadata_path


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
