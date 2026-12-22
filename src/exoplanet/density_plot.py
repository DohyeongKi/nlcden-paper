import argparse
import json
from pathlib import Path
import sys
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "src" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from data_loading import (
    get_exoplanet_variable_spec, load_exoplanet_variable,
)
from estimators import GM_N_INIT
from parameter_grids import get_grid_sha256, get_grid_tags, get_param_grids
from real_data_analysis import analyze_full_data


DATASET = "exoplanet"
VARIABLE = "radius"
DATA_SNAPSHOT_FILENAME = "exoplanet_radius_2026-12-14.csv"
DENSITY_PLOT_FILENAME = "density_plot_split.pdf"
DEFAULT_GRID_TAG = "kde-with-exponential"
N_FOLDS = 10
N_EVALS = 10_000
RANDOM_SEED = 910

LEFT_METHODS = ("nlc", "tv", "gm")
RIGHT_METHODS = ("lc", "kde")
ALL_METHODS = LEFT_METHODS + RIGHT_METHODS
FIGURE_SIZE = (5.0, 2.5)
HISTOGRAM_BINS = 50
HISTOGRAM_COLOR = "gray"
HISTOGRAM_ALPHA = 0.6
X_LIMITS = (-1.6, 0.6)
FULTON_GAP_INTERVAL = (-0.87, -0.75)
FULTON_MARKER_COLOR = "gray"
FULTON_MARKER_LINESTYLE = ":"
FULTON_LABEL_Y_POSITION = 1.02
SHARED_Y_AXIS = False
FONT_SIZE = 8


def main():
    parser = argparse.ArgumentParser(
        description=(
            f"Fit density estimators to the full {DATASET} {VARIABLE} data and "
            "save the split density plot."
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
    data_path = REPO_ROOT / "data" / DATASET / DATA_SNAPSHOT_FILENAME
    plot_path = (
        REPO_ROOT / "plots" / DATASET / VARIABLE / grid_tag
        / DENSITY_PLOT_FILENAME
    )

    print(
        f"Starting full-data analysis and plot generation for "
        f"{DATASET!r}, variable {VARIABLE!r}, using grid {grid_tag!r}.",
        flush=True,
    )

    X, data_metadata, data_sha256 = load_exoplanet_variable(
        data_path, VARIABLE,
    )
    param_grids = get_param_grids(VARIABLE, grid_tag)
    _validate_param_grid_methods(param_grids)
    results = analyze_full_data(
        X, param_grids,
        n_folds=N_FOLDS, n_evals=N_EVALS, random_seed=RANDOM_SEED,
    )

    x_eval = _validate_density_results(results)
    selected_parameters = _get_selected_parameters(results, param_grids)
    fulton_log_radius = find_valley_in_interval(
        x_eval, results["best_model_eval"]["nlc"], FULTON_GAP_INTERVAL,
    )
    if fulton_log_radius is not None:
        print(f"Fulton gap at log10(R_p/R_J) = {fulton_log_radius:.4f}")

    fig = _make_figure(X, results, fulton_log_radius)
    try:
        variable_spec = get_exoplanet_variable_spec(VARIABLE)
        metadata = _build_plot_metadata(
            data_path=data_path,
            data_metadata=data_metadata,
            data_sha256=data_sha256,
            variable_spec=variable_spec,
            grid_tag=grid_tag,
            param_grids=param_grids,
            selected_parameters=selected_parameters,
            n_observations=int(X.size),
            fulton_log_radius=fulton_log_radius,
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


def _validate_param_grid_methods(param_grids):
    expected_methods = set(ALL_METHODS)
    actual_methods = set(param_grids)
    if actual_methods != expected_methods:
        missing = sorted(expected_methods - actual_methods)
        unexpected = sorted(actual_methods - expected_methods)
        raise RuntimeError(
            "Unexpected parameter-grid methods: "
            f"missing={missing}, unexpected={unexpected}."
        )


def _validate_density_results(results):
    x_eval = np.asarray(results["X_eval"], dtype=float).ravel()
    if x_eval.size != N_EVALS:
        raise RuntimeError(
            f"Expected {N_EVALS} evaluation points, received "
            f"{x_eval.size}."
        )
    if not np.all(np.isfinite(x_eval)):
        raise RuntimeError("Evaluation points contain nonfinite values.")
    if np.any(np.diff(x_eval) <= 0):
        raise RuntimeError("Evaluation points are not strictly increasing.")

    model_evaluations = results.get("best_model_eval", {})
    for method in ALL_METHODS:
        if method not in model_evaluations:
            raise RuntimeError(
                f"Missing fitted density for {method.upper()}."
            )

        density = np.asarray(model_evaluations[method], dtype=float).ravel()
        if density.size != x_eval.size:
            raise RuntimeError(
                f"{method.upper()} returned {density.size} density values; "
                f"expected {x_eval.size}."
            )
        if not np.all(np.isfinite(density)):
            raise RuntimeError(
                f"{method.upper()} returned nonfinite density values; "
                "refusing to save an incomplete figure."
            )
        if np.any(density < 0):
            raise RuntimeError(
                f"{method.upper()} returned negative density values; "
                "refusing to save the figure."
            )

    return x_eval


def _get_selected_parameters(results, param_grids):
    best_params = results.get("best_params", {})
    selected_parameters = {}

    for method in ALL_METHODS:
        if method not in best_params:
            raise RuntimeError(
                f"Missing selected parameters for {method.upper()}."
            )

        parameter_names = sorted(param_grids[method])
        parameter_values = best_params[method]
        if len(parameter_names) != len(parameter_values):
            raise RuntimeError(
                f"Cannot associate the selected {method.upper()} parameters "
                "with their names."
            )

        selected_parameters[method] = {
            name: value.item() if isinstance(value, np.generic) else value
            for name, value in zip(parameter_names, parameter_values)
        }

    return selected_parameters


def find_valley_in_interval(x, density, interval):
    """Return the interior density minimum in a fixed interval."""
    x = np.asarray(x, dtype=float).ravel()
    density = np.asarray(density, dtype=float).ravel()
    if x.size != density.size:
        raise ValueError("x and density must have the same length.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(density)):
        raise ValueError("x and density must contain only finite values.")
    if np.any(density < 0):
        raise ValueError("density must be nonnegative.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Evaluation points must be strictly increasing.")

    left, right = interval
    if not np.isfinite(left) or not np.isfinite(right) or left >= right:
        raise ValueError("interval must contain two finite increasing values.")

    in_interval = (x >= left) & (x <= right)
    interval_x = x[in_interval]
    interval_density = density[in_interval]
    if interval_x.size < 3:
        raise RuntimeError(
            f"Fewer than three evaluation points lie in interval {interval}."
        )

    minimum_idx = int(np.argmin(interval_density))
    if minimum_idx in (0, interval_x.size - 1):
        warnings.warn(
            f"No interior NLC valley was found in interval {interval}; "
            f"the minimum occurs at the boundary x = "
            f"{interval_x[minimum_idx]:.4f}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    return float(interval_x[minimum_idx])


def _make_figure(X, results, fulton_log_radius):
    x_eval = results["X_eval"].ravel()
    palette = sns.color_palette("colorblind", n_colors=len(ALL_METHODS))
    method_colors = dict(zip(ALL_METHODS, palette))

    # Separate y-axis scales are intentional for this split figure.
    fig, axes = plt.subplots(
        1, 2, figsize=FIGURE_SIZE, sharey=SHARED_Y_AXIS,
    )

    panels = (
        (axes[0], LEFT_METHODS, "A"), (axes[1], RIGHT_METHODS, "B"),
    )
    for ax, methods, subtitle in panels:
        ax.hist(
            X, bins=HISTOGRAM_BINS, density=True,
            color=HISTOGRAM_COLOR, alpha=HISTOGRAM_ALPHA,
        )
        for method in methods:
            ax.plot(
                x_eval, results["best_model_eval"][method],
                label=method.upper(), color=method_colors[method],
            )

        # Focus on the central radius range; the upper-tail crop is intentional.
        ax.set_xlim(*X_LIMITS)
        ax.set_xlabel(r"$\log_{10}(R_p/R_J)$", fontsize=FONT_SIZE)
        ax.set_ylabel("Density", fontsize=FONT_SIZE)
        ax.set_title(subtitle, loc="left", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.legend(fontsize=FONT_SIZE)

    # Show the NLC-derived Fulton-gap marker only in panel A.
    if fulton_log_radius is not None:
        axes[0].axvline(
            fulton_log_radius,
            linestyle=FULTON_MARKER_LINESTYLE, color=FULTON_MARKER_COLOR,
        )
        axes[0].text(
            fulton_log_radius,
            FULTON_LABEL_Y_POSITION, f"{fulton_log_radius:.2f}",
            transform=axes[0].get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=FONT_SIZE, color=FULTON_MARKER_COLOR, clip_on=False,
        )

    fig.tight_layout()
    return fig


def _build_plot_metadata(
    *, data_path, data_metadata, data_sha256, variable_spec, grid_tag,
    param_grids, selected_parameters, n_observations, fulton_log_radius,
    plot_path,
):
    return {
        "dataset": DATASET,
        "methods": list(ALL_METHODS),
        "variable": VARIABLE,
        "source_column": variable_spec["source_column"],
        "transform": variable_spec["transform"],
        "analysis_scale": variable_spec["analysis_scale"],
        "data": {
            "filename": data_path.name,
            "sha256": data_sha256,
            "source": data_metadata["source"],
            "source_accessed_at": data_metadata["accessed_at"],
            "doi": data_metadata["doi"],
            "snapshot_row_count": data_metadata["row_count"],
            "n_observations": n_observations,
        },
        "parameter_grid": {
            "tag": grid_tag,
            "sha256": get_grid_sha256(param_grids),
            "values": param_grids,
        },
        "analysis": {
            "n_folds": N_FOLDS,
            "n_evals": N_EVALS,
            "random_seed": RANDOM_SEED,
            "selected_parameters": selected_parameters,
        },
        "estimator_settings": {
            "gm": {
                "n_init": GM_N_INIT,
            },
        },
        "fulton_gap": {
            "scale": variable_spec["analysis_scale"],
            "search_interval": list(FULTON_GAP_INTERVAL),
            "location": fulton_log_radius,
        },
        "figure": {
            "filename": plot_path.name,
            "figure_size_inches": list(FIGURE_SIZE),
            "histogram_bins": HISTOGRAM_BINS,
            "histogram_color": HISTOGRAM_COLOR,
            "histogram_alpha": HISTOGRAM_ALPHA,
            "x_limits": list(X_LIMITS),
            "fulton_marker_color": FULTON_MARKER_COLOR,
            "fulton_marker_linestyle": FULTON_MARKER_LINESTYLE,
            "fulton_label_y_position": FULTON_LABEL_Y_POSITION,
            "shared_y_axis": SHARED_Y_AXIS,
            "font_size": FONT_SIZE,
            "left_methods": list(LEFT_METHODS),
            "right_methods": list(RIGHT_METHODS),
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


if __name__ == "__main__":
    main()
