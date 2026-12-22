import argparse
import hashlib
import json
from numbers import Integral
from pathlib import Path
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "src" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from parameter_grids import get_grid_sha256
from result_files import (
    CV_AVG_IN_SUPP_RATIOS_FILENAME,
    PARAMETER_GRID_FILENAME, RUN_METADATA_FILENAME,
    SQUARED_HELLINGER_DISTANCES_FILENAME,
)
from simulation import REPETITION_INDEX_NAME


DATASET = "lognormal_mixt"
SAMPLE_SIZES = (200, 500, 1000, 2000)

ALL_METHODS = ("nlc", "tv", "gm", "lc", "kde")
PANEL_LABELS = ("A", "B", "C", "D")
PANEL_ROWS = 2
PANEL_COLUMNS = 2
FIGURE_SIZE = (4.0, 4.0)
FONT_SIZE = 8
X_TICKS = tuple(range(1, len(ALL_METHODS) + 1))
SHARED_X_AXIS = True
SHARED_Y_AXIS = True

RANK_METHOD = "average"
RANK_ASCENDING = True
RANK_NA_OPTION = "bottom"

LEGEND_LOCATION = "lower center"
LEGEND_N_COLUMNS = len(ALL_METHODS)
LEGEND_FRAME_ON = False
LEGEND_BBOX_TO_ANCHOR = (0.5, 0.0)
TIGHT_LAYOUT_RECT = (0.0, 0.03, 1.0, 1.0)

RANK_PLOT_FILENAME_TEMPLATE = "{sample_size_tag}_rank_plot.pdf"

SHARED_RUN_METADATA_FIELDS = (
    "data_generation", "parameter_grid", "methods", "estimator_settings",
    "n_reps", "n_folds", "n_evals",
    "evaluation_interval", "squared_hellinger_integration_rule",
    "random_seed", "repetition_seed_rule",
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Load repeated lognormal-mixture experiment results and save "
            "the squared-Hellinger rank plot by sample size."
        )
    )
    parser.add_argument(
        "--sample-sizes", nargs=len(PANEL_LABELS),
        type=int, default=SAMPLE_SIZES, metavar="N",
        help=(
            "Four sample sizes to plot in increasing panel order "
            f"(default: {' '.join(map(str, SAMPLE_SIZES))})."
        ),
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display the figure after saving it.",
    )
    args = parser.parse_args()
    try:
        sample_sizes = _validate_sample_sizes(args.sample_sizes)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    run(sample_sizes, show=args.show)


def run(sample_sizes=SAMPLE_SIZES, *, show=False):
    sample_sizes = _validate_sample_sizes(sample_sizes)
    result_root = REPO_ROOT / "results" / DATASET
    sample_size_tag = "_".join(
        f"n{n_samples}" for n_samples in sample_sizes
    )
    plot_filename = RANK_PLOT_FILENAME_TEMPLATE.format(
        sample_size_tag=sample_size_tag
    )
    plot_path = REPO_ROOT / "plots" / DATASET / plot_filename

    print(
        "Starting rank-plot generation from repeated-experiment results for "
        f"{DATASET!r} with sample sizes {sample_sizes}.",
        flush=True,
    )

    squared_hellingers_by_sample_size = {}
    run_metadata_by_sample_size = {}
    param_grids_by_sample_size = {}
    source_file_sha256_by_sample_size = {}
    cv_average_in_support_ratio_by_sample_size = {}
    result_dirs_by_sample_size = {}

    for n_samples in sample_sizes:
        result_dir = result_root / f"n{n_samples}"
        (
            squared_hellingers,
            run_metadata, param_grids, source_file_sha256,
            cv_average_in_support_ratio,
        ) = _load_and_validate_results(result_dir, n_samples)

        squared_hellingers_by_sample_size[n_samples] = squared_hellingers
        run_metadata_by_sample_size[n_samples] = run_metadata
        param_grids_by_sample_size[n_samples] = param_grids
        source_file_sha256_by_sample_size[n_samples] = source_file_sha256
        cv_average_in_support_ratio_by_sample_size[n_samples] = (
            cv_average_in_support_ratio
        )
        result_dirs_by_sample_size[n_samples] = result_dir

    _validate_shared_run_metadata(
        run_metadata_by_sample_size, sample_sizes,
    )
    ranks_by_sample_size = {
        n_samples: _compute_ranks(
            squared_hellingers_by_sample_size[n_samples]
        )
        for n_samples in sample_sizes
    }
    _print_cv_average_in_support_ratios(
        cv_average_in_support_ratio_by_sample_size, sample_sizes,
    )

    fig = _make_figure(ranks_by_sample_size, sample_sizes)
    try:
        metadata = _build_plot_metadata(
            sample_sizes=sample_sizes,
            run_metadata_by_sample_size=run_metadata_by_sample_size,
            param_grids_by_sample_size=param_grids_by_sample_size,
            source_file_sha256_by_sample_size=(
                source_file_sha256_by_sample_size
            ),
            cv_average_in_support_ratio_by_sample_size=(
                cv_average_in_support_ratio_by_sample_size
            ),
            result_dirs_by_sample_size=result_dirs_by_sample_size,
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


def _validate_sample_sizes(sample_sizes):
    try:
        sample_sizes = tuple(sample_sizes)
    except TypeError as error:
        raise TypeError("sample_sizes must be an iterable of integers.") from error

    if len(sample_sizes) != len(PANEL_LABELS):
        raise ValueError(
            f"sample_sizes must contain exactly {len(PANEL_LABELS)} values; "
            f"received {len(sample_sizes)}."
        )

    validated_sample_sizes = []
    for n_samples in sample_sizes:
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral):
            raise TypeError(
                "Each sample size must be an integer; "
                f"received {n_samples!r}."
            )
        if n_samples <= 0:
            raise ValueError(
                "Each sample size must be positive; "
                f"received {n_samples!r}."
            )
        validated_sample_sizes.append(int(n_samples))

    if any(
        left >= right
        for left, right in zip(
            validated_sample_sizes,
            validated_sample_sizes[1:],
        )
    ):
        raise ValueError("sample_sizes must be strictly increasing.")

    return tuple(validated_sample_sizes)


def _load_and_validate_results(result_dir, n_samples):
    if not result_dir.is_dir():
        raise FileNotFoundError(
            f"Repeated-experiment result directory does not exist: {result_dir}"
        )

    run_metadata_path = result_dir / RUN_METADATA_FILENAME
    parameter_grid_path = result_dir / PARAMETER_GRID_FILENAME
    squared_hellingers_path = (
        result_dir / SQUARED_HELLINGER_DISTANCES_FILENAME
    )
    cv_in_support_ratios_path = (
        result_dir / CV_AVG_IN_SUPP_RATIOS_FILENAME
    )
    required_paths = (
        run_metadata_path,
        parameter_grid_path,
        squared_hellingers_path,
        cv_in_support_ratios_path,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required result file does not exist: {path}"
            )

    with run_metadata_path.open(encoding="utf-8") as file:
        run_metadata = json.load(file)

    if run_metadata.get("dataset") != DATASET:
        raise ValueError(
            f"Unexpected dataset in {run_metadata_path}: expected "
            f"{DATASET!r}, received {run_metadata.get('dataset')!r}."
        )

    actual_n_samples = run_metadata.get("n_samples")
    if (
        isinstance(actual_n_samples, bool)
        or not isinstance(actual_n_samples, int)
        or actual_n_samples != n_samples
    ):
        raise ValueError(
            f"Unexpected sample size in {run_metadata_path}: expected "
            f"{n_samples}, received {actual_n_samples!r}."
        )

    parameter_grid_metadata = run_metadata.get("parameter_grid")
    if not isinstance(parameter_grid_metadata, dict):
        raise ValueError(
            f"Missing parameter-grid metadata in {run_metadata_path}."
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
    for path in (
        parameter_grid_path,
        squared_hellingers_path,
        cv_in_support_ratios_path,
    ):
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
            f"Parameter-grid hash mismatch for {parameter_grid_path}: "
            f"expected {expected_grid_sha256}, received "
            f"{parameter_grid_sha256}."
        )

    squared_hellingers = _load_result_frame(
        squared_hellingers_path, n_reps=n_reps, methods=methods,
        description="Squared Hellinger distances",
    )
    cv_in_support_ratios = _load_result_frame(
        cv_in_support_ratios_path, n_reps=n_reps, methods=methods,
        description="Cross-validation in-support ratios",
    )

    _validate_fit_outcomes(
        run_metadata, squared_hellingers,
        run_metadata_path, squared_hellingers_path,
    )
    all_missing = squared_hellingers.isna().all(axis=1)
    if all_missing.any():
        rep_indices = squared_hellingers.index[all_missing].tolist()
        raise RuntimeError(
            "No method produced a valid squared Hellinger distance for "
            f"repetitions {rep_indices} in {squared_hellingers_path}."
        )

    cv_average_in_support_ratio = _get_cv_average_in_support_ratio(
        cv_in_support_ratios, cv_in_support_ratios_path,
    )
    return (
        squared_hellingers.loc[:, list(ALL_METHODS)],
        run_metadata, param_grids, source_file_sha256,
        cv_average_in_support_ratio,
    )


def _load_result_frame(path, *, n_reps, methods, description):
    try:
        frame = pd.read_csv(path, index_col=REPETITION_INDEX_NAME)
    except ValueError as error:
        raise ValueError(
            f"{path} does not contain the required "
            f"{REPETITION_INDEX_NAME!r} index."
        ) from error

    expected_index = list(range(n_reps))
    if len(frame) != n_reps:
        raise ValueError(
            f"Unexpected row count in {path}: expected {n_reps}, "
            f"received {len(frame)}."
        )
    if frame.index.tolist() != expected_index:
        raise ValueError(
            f"Unexpected repetition index in {path}: expected "
            f"{expected_index}, received {frame.index.tolist()}."
        )
    if frame.columns.tolist() != methods:
        raise ValueError(
            f"Unexpected columns in {path}: expected {methods}, "
            f"received {frame.columns.tolist()}."
        )

    try:
        return frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} in {path} must be numeric.") from error


def _validate_fit_outcomes(
    run_metadata, squared_hellingers,
    run_metadata_path, squared_hellingers_path,
):
    n_reps = run_metadata["n_reps"]
    methods = run_metadata["methods"]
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

        observed_failures = int(squared_hellingers[method].isna().sum())
        if observed_failures != failed_repetitions:
            raise ValueError(
                f"Fit-outcome mismatch for {method!r}: metadata records "
                f"{failed_repetitions} failed repetitions, but "
                f"{squared_hellingers_path} contains {observed_failures} "
                "missing distances."
            )


def _get_cv_average_in_support_ratio(cv_in_support_ratios, path):
    values = cv_in_support_ratios.to_numpy(dtype=float)
    reference_values = values[:, 0]
    if not np.allclose(
        values, reference_values[:, np.newaxis], equal_nan=True,
    ):
        raise ValueError(
            "Cross-validation in-support ratios differ across methods in "
            f"{path}."
        )

    nonmissing_values = reference_values[~np.isnan(reference_values)]
    if nonmissing_values.size == 0:
        raise ValueError(
            f"Cross-validation in-support ratios are all missing in {path}."
        )
    if (
        not np.all(np.isfinite(nonmissing_values))
        or np.any(nonmissing_values < 0)
        or np.any(nonmissing_values > 1)
    ):
        raise ValueError(
            "Cross-validation in-support ratios must be finite and between "
            f"zero and one when present: {path}."
        )
    return float(np.mean(nonmissing_values))


def _validate_shared_run_metadata(run_metadata_by_sample_size, sample_sizes):
    reference_sample_size = sample_sizes[0]
    reference_metadata = run_metadata_by_sample_size[reference_sample_size]

    for field in SHARED_RUN_METADATA_FIELDS:
        if field not in reference_metadata:
            raise ValueError(
                f"Missing shared field {field!r} in metadata for "
                f"n_samples={reference_sample_size}."
            )

        expected_value = reference_metadata[field]
        for n_samples in sample_sizes[1:]:
            metadata = run_metadata_by_sample_size[n_samples]
            if field not in metadata:
                raise ValueError(
                    f"Missing shared field {field!r} in metadata for "
                    f"n_samples={n_samples}."
                )
            actual_value = metadata[field]
            if actual_value != expected_value:
                raise ValueError(
                    f"Inconsistent {field!r} across sample sizes: "
                    f"n_samples={reference_sample_size} has "
                    f"{expected_value!r}, while n_samples={n_samples} has "
                    f"{actual_value!r}."
                )


def _compute_ranks(squared_hellingers):
    return squared_hellingers.rank(
        axis=1,
        method=RANK_METHOD, ascending=RANK_ASCENDING, na_option=RANK_NA_OPTION,
    )


def _print_cv_average_in_support_ratios(
    cv_average_in_support_ratio_by_sample_size,
    sample_sizes,
):
    print("Average proportion of in-support validation observations:")
    for n_samples in sample_sizes:
        average_ratio = cv_average_in_support_ratio_by_sample_size[n_samples]
        print(f"  n = {n_samples}: {average_ratio:.5f}")


def _make_figure(ranks_by_sample_size, sample_sizes):
    method_labels = tuple(method.upper() for method in ALL_METHODS)
    palette = sns.color_palette("colorblind", n_colors=len(ALL_METHODS))
    method_colors = dict(zip(method_labels, palette))

    fig, axes = plt.subplots(
        PANEL_ROWS, PANEL_COLUMNS,
        figsize=FIGURE_SIZE, sharex=SHARED_X_AXIS, sharey=SHARED_Y_AXIS,
    )
    axes = axes.ravel()

    for panel_idx, (ax, n_samples, panel_label) in enumerate(
        zip(axes, sample_sizes, PANEL_LABELS)
    ):
        rank_long = ranks_by_sample_size[n_samples].melt(
            var_name="Method",
            value_name="Rank",
        )
        rank_long["Method"] = rank_long["Method"].str.upper()

        sns.ecdfplot(
            data=rank_long, x="Rank",
            hue="Method", hue_order=method_labels, palette=method_colors,
            ax=ax, legend=(panel_idx == 0),
        )
        ax.set_xticks(X_TICKS)
        ax.set_title(
            f"{panel_label}. n = {n_samples}", loc="left", fontsize=FONT_SIZE,
        )
        ax.set_xlabel("Hellinger Distance Rank", fontsize=FONT_SIZE)
        ax.set_ylabel("Cumulative Probability", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)

    legend = axes[0].get_legend()
    if legend is None:
        raise RuntimeError("The rank plot did not produce a method legend.")
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.texts]
    legend.remove()

    fig.tight_layout(rect=TIGHT_LAYOUT_RECT)
    fig.legend(
        handles, labels,
        loc=LEGEND_LOCATION, ncol=LEGEND_N_COLUMNS,
        fontsize=FONT_SIZE, frameon=LEGEND_FRAME_ON,
        bbox_to_anchor=LEGEND_BBOX_TO_ANCHOR,
    )
    return fig


def _build_plot_metadata(
    *, sample_sizes, run_metadata_by_sample_size, param_grids_by_sample_size,
    source_file_sha256_by_sample_size,
    cv_average_in_support_ratio_by_sample_size, result_dirs_by_sample_size,
    plot_path,
):
    reference_sample_size = sample_sizes[0]
    reference_metadata = run_metadata_by_sample_size[reference_sample_size]
    reference_param_grids = param_grids_by_sample_size[reference_sample_size]

    source_results = []
    runs = []
    for n_samples in sample_sizes:
        source_file_sha256 = source_file_sha256_by_sample_size[n_samples]
        source_results.append(
            {
                "n_samples": n_samples,
                "directory": result_dirs_by_sample_size[n_samples]
                .relative_to(REPO_ROOT)
                .as_posix(),
                "run_metadata": {
                    "filename": RUN_METADATA_FILENAME,
                    "sha256": source_file_sha256[RUN_METADATA_FILENAME],
                },
                "parameter_grid": {
                    "filename": PARAMETER_GRID_FILENAME,
                    "sha256": source_file_sha256[PARAMETER_GRID_FILENAME],
                },
                "squared_hellinger_distances": {
                    "filename": SQUARED_HELLINGER_DISTANCES_FILENAME,
                    "sha256": source_file_sha256[
                        SQUARED_HELLINGER_DISTANCES_FILENAME
                    ],
                },
                "cv_average_in_support_ratios": {
                    "filename": CV_AVG_IN_SUPP_RATIOS_FILENAME,
                    "sha256": source_file_sha256[
                        CV_AVG_IN_SUPP_RATIOS_FILENAME
                    ],
                },
            }
        )
        runs.append(
            {
                "n_samples": n_samples,
                "fit_outcomes": run_metadata_by_sample_size[n_samples][
                    "fit_outcomes"
                ],
                "cv_average_in_support_ratio": (
                    cv_average_in_support_ratio_by_sample_size[n_samples]
                ),
            }
        )

    return {
        "dataset": DATASET,
        "methods": list(ALL_METHODS),
        "sample_sizes": list(sample_sizes),
        "data_generation": reference_metadata["data_generation"],
        "parameter_grid": {
            "sha256": reference_metadata["parameter_grid"]["sha256"],
            "values": reference_param_grids,
        },
        "source_results": source_results,
        "repeated_experiments": {
            "n_reps": reference_metadata["n_reps"],
            "n_folds": reference_metadata["n_folds"],
            "n_evals": reference_metadata["n_evals"],
            "evaluation_interval": reference_metadata[
                "evaluation_interval"
            ],
            "squared_hellinger_integration_rule": reference_metadata[
                "squared_hellinger_integration_rule"
            ],
            "random_seed": reference_metadata["random_seed"],
            "repetition_seed_rule": reference_metadata[
                "repetition_seed_rule"
            ],
            "estimator_settings": reference_metadata["estimator_settings"],
            "runs": runs,
        },
        "ranking": {
            "metric": "squared_hellinger_distance",
            "methods": list(ALL_METHODS),
            "lower_value_is_better": RANK_ASCENDING,
            "scope": "within_repetition_and_sample_size",
            "tie_method": RANK_METHOD,
            "missing_value_policy": RANK_NA_OPTION,
            "summary": "empirical_cdf",
        },
        "figure": {
            "filename": plot_path.name,
            "figure_size_inches": list(FIGURE_SIZE),
            "font_size": FONT_SIZE,
            "layout": [PANEL_ROWS, PANEL_COLUMNS],
            "panel_labels": list(PANEL_LABELS),
            "panel_sample_sizes": list(sample_sizes),
            "x_ticks": list(X_TICKS),
            "shared_x_axis": SHARED_X_AXIS,
            "shared_y_axis": SHARED_Y_AXIS,
            "legend_location": LEGEND_LOCATION,
            "legend_n_columns": LEGEND_N_COLUMNS,
            "legend_frame_on": LEGEND_FRAME_ON,
            "legend_bbox_to_anchor": list(LEGEND_BBOX_TO_ANCHOR),
            "tight_layout_rect": list(TIGHT_LAYOUT_RECT),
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
