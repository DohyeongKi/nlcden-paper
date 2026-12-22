from pathlib import Path
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from result_files import (
    BEST_CV_SCORES_FILENAME, CV_AVG_IN_SUPP_RATIOS_FILENAME,
    SQUARED_HELLINGER_DISTANCES_FILENAME,
    get_best_params_filename,
)


REPETITION_INDEX_NAME = "rep_idx"
SQUARED_HELLINGER_INTEGRATION_RULE = "riemann_sum"


def repeat_exps(
    true_density, n_samples, param_grids, *, n_reps, n_folds=10,
    n_evals=10000, random_seed=910, n_jobs=-1,
    path_to_results="results/",
):
    result_dir = Path(path_to_results)
    result_dir.mkdir(parents=True, exist_ok=True)

    results = Parallel(n_jobs=n_jobs)(
        delayed(run_single_repeat)(
            true_density, n_samples, param_grids,
            rep_idx=rep_idx, n_folds=n_folds, n_evals=n_evals,
            random_seed=random_seed,
        ) for rep_idx in range(n_reps)
    )

    methods = list(param_grids.keys())
    sq_hellingers = {method: [] for method in methods}
    best_params = {method: [] for method in methods}
    best_cv_scores = {method: [] for method in methods}
    cv_avg_in_supp_ratios = {method: [] for method in methods}

    for result in results:
        for method in methods:
            sq_hellingers[method].append(result["sq_hellingers"][method])
            best_params[method].append(result["best_params"][method])
            best_cv_scores[method].append(result["best_cv_scores"][method])
            cv_avg_in_supp_ratios[method].append(
                result["cv_avg_in_supp_ratio"][method]
            )

    pd.DataFrame(sq_hellingers, columns=methods).to_csv(
        result_dir / SQUARED_HELLINGER_DISTANCES_FILENAME,
        index_label=REPETITION_INDEX_NAME,
    )
    pd.DataFrame(best_cv_scores, columns=methods).to_csv(
        result_dir / BEST_CV_SCORES_FILENAME,
        index_label=REPETITION_INDEX_NAME,
    )
    pd.DataFrame(cv_avg_in_supp_ratios, columns=methods).to_csv(
        result_dir / CV_AVG_IN_SUPP_RATIOS_FILENAME,
        index_label=REPETITION_INDEX_NAME,
    )
    for method in methods:
        pd.DataFrame(
            best_params[method], columns=sorted(param_grids[method])
        ).to_csv(
            result_dir / get_best_params_filename(method),
            index_label=REPETITION_INDEX_NAME,
        )


def run_single_repeat(
    true_density, n_samples, param_grids, *, rep_idx=0, n_folds=10,
    n_evals=10000, random_seed=910,
):
    from sklearn.model_selection import KFold

    from parameter_tuning import tune_params

    rep_random_seed = random_seed + rep_idx
    X_train = true_density.sample(
        n_samples, random_seed=rep_random_seed,
    )
    X_train = np.asarray(X_train, dtype=float).reshape(-1, 1)
    cv_splits = list(
        KFold(
            n_splits=n_folds, shuffle=True, random_state=rep_random_seed
        ).split(X_train)
    )
    evaluation_left, evaluation_right = true_density.evaluation_interval
    eval_bin_width = (evaluation_right - evaluation_left) / n_evals
    X_eval = np.linspace(
        evaluation_left, evaluation_right, n_evals, endpoint=False,
    ).reshape(-1, 1)
    true_eval = np.asarray(
        true_density.evaluate(X_eval), dtype=float
    ).ravel()

    sq_hellingers = {}
    best_params = {}
    best_cv_scores = {}
    best_model_eval = {}
    cv_avg_in_supp_ratio = {}

    for method in param_grids.keys():
        tuning_result = tune_params(
            X_train, cv_splits, method, param_grids[method],
            rep_idx=rep_idx, random_seed=rep_random_seed,
        )

        if tuning_result.best_model is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                best_model_eval[method] = np.exp(
                    np.array(
                        tuning_result.best_model.score_samples(X_eval)
                    ).ravel()
                )
                squared_root_difference = (
                    np.sqrt(best_model_eval[method]) - np.sqrt(true_eval)
                ) ** 2
                squared_hellinger = (
                    0.5 * eval_bin_width * np.sum(squared_root_difference)
                )

            if not np.isfinite(squared_hellinger) or squared_hellinger < 0:
                warnings.warn(
                    f"At iteration {rep_idx}, {method.upper()} produced an "
                    "invalid squared Hellinger distance; recording the "
                    "repetition as failed."
                )
                squared_hellinger = np.nan

            sq_hellingers[method] = squared_hellinger
        else:
            warnings.warn(
                f"At iteration {rep_idx}, it fails to train {method.upper()} "
                "with the best parameters selected from cross-validation."
            )
            best_model_eval[method] = np.full(n_evals, np.nan)
            sq_hellingers[method] = np.nan

        best_params[method] = [
            tuning_result.best_params[name]
            for name in sorted(param_grids[method])
        ]
        best_cv_scores[method] = float(tuning_result.best_score)
        cv_avg_in_supp_ratio[method] = tuning_result.cv_avg_in_supp_ratio

    return {
        "sq_hellingers": sq_hellingers,
        "best_params": best_params,
        "best_cv_scores": best_cv_scores,
        "X_train": X_train,
        "X_eval": X_eval,
        "true_eval": true_eval,
        "best_model_eval": best_model_eval,
        "cv_avg_in_supp_ratio": cv_avg_in_supp_ratio,
    }
