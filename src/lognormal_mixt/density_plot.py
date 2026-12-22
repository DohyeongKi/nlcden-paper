import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "src" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from density import (
    Density, EVALUATION_INTERVAL,
    MIXTURE_LOG_MEANS, MIXTURE_LOG_STANDARD_DEVIATIONS,
    MIXTURE_SHIFTS, MIXTURE_WEIGHTS, N_COMPONENTS,
)
from estimators import GM_N_INIT
from parameter_grids import get_grid_sha256, get_param_grids
from simulation import (
    SQUARED_HELLINGER_INTEGRATION_RULE, run_single_repeat,
)


DATASET = "lognormal_mixt"
DENSITY_PLOT_FILENAME_TEMPLATE = "n{n_samples}_density_plot_split.pdf"
N_SAMPLES = 500
N_FOLDS = 10
N_EVALS = 10_000
RANDOM_SEED = 910

LEFT_METHODS = ("nlc", "tv", "gm")
RIGHT_METHODS = ("lc", "kde")
ALL_METHODS = LEFT_METHODS + RIGHT_METHODS
FIGURE_SIZE = (5.0, 2.5)
HISTOGRAM_BINS = 30
HISTOGRAM_COLOR = "gray"
HISTOGRAM_ALPHA = 0.6
TRUE_DENSITY_COLOR = "black"
X_LIMITS = (0.0, 26.0)
X_TICKS = tuple(range(0, 30, 5))
SHARED_Y_AXIS = True
FONT_SIZE = 8


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run one lognormal-mixture density-estimation analysis and "
            "save the split density plot."
        )
    )
    parser.add_argument(
        "--n-samples", type=int, default=N_SAMPLES,
        help="Number of simulated observations (default: %(default)s).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display the figure after saving it.",
    )
    args = parser.parse_args()
    if args.n_samples < N_FOLDS:
        parser.error(f"--n-samples must be at least {N_FOLDS}.")
    run(args.n_samples, show=args.show)


def run(n_samples, *, show=False):
    if isinstance(n_samples, bool) or not isinstance(
        n_samples, (int, np.integer)
    ):
        raise TypeError(
            f"n_samples must be an integer; received {n_samples!r}."
        )
    if n_samples < N_FOLDS:
        raise ValueError(
            f"n_samples must be at least {N_FOLDS}; received {n_samples}."
        )
    n_samples = int(n_samples)

    plot_path = (
        REPO_ROOT / "plots" / DATASET
        / DENSITY_PLOT_FILENAME_TEMPLATE.format(n_samples=n_samples)
    )

    print(
        f"Starting single-repetition analysis and plot generation for "
        f"{DATASET!r} with n_samples={n_samples}.",
        flush=True,
    )

    true_density = Density()
    param_grids = get_param_grids()
    _validate_param_grid_methods(param_grids)
    results = run_single_repeat(
        true_density, n_samples, param_grids,
        n_folds=N_FOLDS, n_evals=N_EVALS, random_seed=RANDOM_SEED,
    )

    X_train, x_eval, true_eval = _validate_density_results(
        results, n_samples,
    )
    selected_parameters = _get_selected_parameters(results, param_grids)
    best_cv_scores = _get_validated_method_scalars(
        results, "best_cv_scores",
        description="best cross-validation score",
    )
    cv_avg_in_supp_ratios = _get_validated_method_scalars(
        results, "cv_avg_in_supp_ratio",
        description="average in-support ratio",
        minimum=0.0, maximum=1.0,
    )
    error_metrics = {
        "squared_hellinger_distance": _get_validated_method_scalars(
            results, "sq_hellingers",
            description="squared Hellinger distance",
            minimum=0.0,
        ),
    }
    sample_sha256 = _get_sample_sha256(X_train)

    fig = _make_figure(X_train, x_eval, true_eval, results)
    try:
        metadata = _build_plot_metadata(
            n_samples=n_samples,
            sample_sha256=sample_sha256,
            param_grids=param_grids,
            selected_parameters=selected_parameters,
            best_cv_scores=best_cv_scores,
            cv_avg_in_supp_ratios=cv_avg_in_supp_ratios,
            error_metrics=error_metrics,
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


def _validate_density_results(results, n_samples):
    X_train = np.asarray(results["X_train"], dtype=float).ravel()
    if X_train.size != n_samples:
        raise RuntimeError(
            f"Expected {n_samples} simulated observations, received "
            f"{X_train.size}."
        )
    if not np.all(np.isfinite(X_train)):
        raise RuntimeError("Simulated observations contain nonfinite values.")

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
    evaluation_left, evaluation_right = EVALUATION_INTERVAL
    eval_bin_width = (evaluation_right - evaluation_left) / N_EVALS
    if not np.allclose(np.diff(x_eval), eval_bin_width):
        raise RuntimeError(
            "Evaluation points are not uniformly spaced using the "
            "configured bin width."
        )
    if not np.isclose(x_eval[0], evaluation_left) or not np.isclose(
        x_eval[-1] + eval_bin_width, evaluation_right
    ):
        raise RuntimeError(
            "Evaluation points do not form a left-endpoint grid over "
            f"the configured interval {EVALUATION_INTERVAL}."
        )

    true_eval = np.asarray(results["true_eval"], dtype=float).ravel()
    _validate_density_curve("True density", true_eval, x_eval.size)

    model_evaluations = results.get("best_model_eval", {})
    for method in ALL_METHODS:
        if method not in model_evaluations:
            raise RuntimeError(
                f"Missing fitted density for {method.upper()}."
            )
        density = np.asarray(model_evaluations[method], dtype=float).ravel()
        _validate_density_curve(method.upper(), density, x_eval.size)

    return X_train, x_eval, true_eval


def _validate_density_curve(name, density, expected_size):
    if density.size != expected_size:
        raise RuntimeError(
            f"{name} contains {density.size} density values; expected "
            f"{expected_size}."
        )
    if not np.all(np.isfinite(density)):
        raise RuntimeError(
            f"{name} contains nonfinite density values; refusing to save "
            "an incomplete figure."
        )
    if np.any(density < 0):
        raise RuntimeError(
            f"{name} contains negative density values; refusing to save "
            "the figure."
        )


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


def _get_validated_method_scalars(
    results, result_name, *, description, minimum=None, maximum=None,
):
    result_values = results.get(result_name, {})
    method_scalars = {}

    for method in ALL_METHODS:
        if method not in result_values:
            raise RuntimeError(
                f"Missing {description} for {method.upper()}."
            )

        value = float(result_values[method])
        if not np.isfinite(value):
            raise RuntimeError(
                f"The {description} for {method.upper()} is nonfinite."
            )
        if minimum is not None and value < minimum:
            raise RuntimeError(
                f"The {description} for {method.upper()} is below "
                f"{minimum}: {value}."
            )
        if maximum is not None and value > maximum:
            raise RuntimeError(
                f"The {description} for {method.upper()} is above "
                f"{maximum}: {value}."
            )
        method_scalars[method] = value

    return method_scalars


def _get_sample_sha256(X_train):
    canonical_sample = np.asarray(X_train, dtype="<f8").ravel(order="C")
    return hashlib.sha256(
        canonical_sample.tobytes(order="C")
    ).hexdigest()


def _make_figure(X_train, x_eval, true_eval, results):
    palette = sns.color_palette("colorblind", n_colors=len(ALL_METHODS))
    method_colors = dict(zip(ALL_METHODS, palette))

    # A shared y-axis is intentional for this split figure.
    fig, axes = plt.subplots(
        1, 2, figsize=FIGURE_SIZE, sharey=SHARED_Y_AXIS,
    )

    panels = (
        (axes[0], LEFT_METHODS, "A"), (axes[1], RIGHT_METHODS, "B"),
    )
    for ax, methods, subtitle in panels:
        ax.hist(
            X_train, bins=HISTOGRAM_BINS, density=True,
            color=HISTOGRAM_COLOR, alpha=HISTOGRAM_ALPHA,
        )
        ax.plot(
            x_eval, true_eval, label="True density", color=TRUE_DENSITY_COLOR,
        )
        for method in methods:
            ax.plot(
                x_eval, results["best_model_eval"][method],
                label=method.upper(), color=method_colors[method],
            )

        # Focus on the central range; the upper-tail crop is intentional.
        ax.set_xlim(*X_LIMITS)
        ax.set_xticks(X_TICKS)
        ax.set_xlabel("x", fontsize=FONT_SIZE)
        ax.set_title(subtitle, loc="left", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.legend(fontsize=FONT_SIZE)

    axes[0].set_ylabel("Density", fontsize=FONT_SIZE)
    fig.tight_layout()
    return fig


def _build_plot_metadata(
    *, n_samples, sample_sha256, param_grids, selected_parameters,
    best_cv_scores, cv_avg_in_supp_ratios, error_metrics, plot_path,
):
    return {
        "dataset": DATASET,
        "methods": list(ALL_METHODS),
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
        "generated_sample": {
            "n_observations": n_samples,
            "sha256": sample_sha256,
            "sha256_dtype": "little-endian float64",
            "sha256_order": "C",
        },
        "parameter_grid": {
            "sha256": get_grid_sha256(param_grids),
            "values": param_grids,
        },
        "analysis": {
            "n_samples": n_samples,
            "n_folds": N_FOLDS,
            "n_evals": N_EVALS,
            "evaluation_interval": list(EVALUATION_INTERVAL),
            "random_seed": RANDOM_SEED,
            "selected_parameters": selected_parameters,
            "best_cv_scores": best_cv_scores,
            "cv_average_in_support_ratios": cv_avg_in_supp_ratios,
            "squared_hellinger_integration_rule": (
                SQUARED_HELLINGER_INTEGRATION_RULE
            ),
            "error_metrics": error_metrics,
        },
        "estimator_settings": {
            "gm": {
                "n_init": GM_N_INIT,
            },
        },
        "figure": {
            "filename": plot_path.name,
            "figure_size_inches": list(FIGURE_SIZE),
            "histogram_bins": HISTOGRAM_BINS,
            "histogram_color": HISTOGRAM_COLOR,
            "histogram_alpha": HISTOGRAM_ALPHA,
            "true_density_color": TRUE_DENSITY_COLOR,
            "x_limits": list(X_LIMITS),
            "x_ticks": list(X_TICKS),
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
