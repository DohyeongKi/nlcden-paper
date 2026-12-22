from pathlib import Path
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from result_files import (
    BEST_CV_SCORES_FILENAME, CV_AVG_IN_SUPP_RATIOS_FILENAME,
    TEST_IN_SUPP_RATIO_FILENAME, TEST_SCORES_FILENAME,
    get_best_params_filename,
)


REPETITION_INDEX_NAME = "rep_idx"


def analyze_full_data(
    X, param_grids, *, n_folds=10, n_evals=10000, random_seed=910
):
    from sklearn.model_selection import KFold

    from parameter_tuning import tune_params

    X = np.asarray(X, dtype=np.float64).reshape(-1, 1)

    cv_splits = list(
        KFold(
            n_splits=n_folds, shuffle=True, random_state=random_seed
        ).split(X)
    )
    X_eval = np.linspace(np.min(X), np.max(X), n_evals).reshape(-1, 1)

    best_params = {}
    best_model_eval = {}

    for method in param_grids.keys():
        tuning_result = tune_params(
            X, cv_splits, method, param_grids[method],
            random_seed=random_seed,
        )

        if tuning_result.best_model is not None:
            best_model_eval[method] = np.exp(
                np.array(tuning_result.best_model.score_samples(X_eval)).ravel()
            )
        else: 
            warnings.warn(
                f"It fails to train {method.upper()} with the best parameters "
                "selected from cross-validation."
            )
            best_model_eval[method] = np.full(n_evals, np.nan)

        best_params[method] = [
            tuning_result.best_params[name]
            for name in sorted(param_grids[method])
        ]

    return {
        "best_params": best_params,
        "X_eval": X_eval,
        "best_model_eval": best_model_eval,
    }


def repeat_exps(
    X, param_grids, *, n_reps, n_folds=10, test_ratio=0.2,
    random_seed=910, n_jobs=-1, path_to_results="results/",
):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 1)
    result_dir = Path(path_to_results)
    result_dir.mkdir(parents=True, exist_ok=True)

    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_single_repeat)(
            X, param_grids,
            rep_idx=rep_idx, n_folds=n_folds, test_ratio=test_ratio,
            random_seed=random_seed,
        ) for rep_idx in range(n_reps)
    )

    methods = list(param_grids.keys())
    test_scores = {method: [] for method in methods}
    best_params = {method: [] for method in methods}
    best_cv_scores = {method: [] for method in methods}
    cv_avg_in_supp_ratios = {method: [] for method in methods}
    test_in_supp_ratios = []

    for result in results:
        for method in methods:
            test_scores[method].append(result["test_scores"][method])
            best_params[method].append(result["best_params"][method])
            best_cv_scores[method].append(
                result["best_cv_scores"][method]
            )
            cv_avg_in_supp_ratios[method].append(
                result["cv_avg_in_supp_ratios"][method]
            )
        test_in_supp_ratios.append(result["test_in_supp_ratio"])

    pd.DataFrame(test_scores, columns=methods).to_csv(
        result_dir / TEST_SCORES_FILENAME,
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
    
    pd.DataFrame({"test_in_supp_ratio": test_in_supp_ratios}).to_csv(
        result_dir / TEST_IN_SUPP_RATIO_FILENAME,
        index_label=REPETITION_INDEX_NAME,
    )


def _run_single_repeat(
    X, param_grids, *, rep_idx, n_folds, test_ratio, random_seed
):
    from sklearn.model_selection import KFold, train_test_split

    from parameter_tuning import tune_params

    rep_random_seed = random_seed + rep_idx
    X_train, X_test = train_test_split(
        X, test_size=test_ratio, random_state=rep_random_seed
    )

    is_in_supp = (
        (X_test.ravel() >= np.min(X_train)) 
        & (X_test.ravel() <= np.max(X_train))
    )
    if not np.any(is_in_supp):
        raise RuntimeError(
            f"At iteration {rep_idx}, all test data are outside of the "
            "support of training data."
        )
    X_test_in_supp = X_test[is_in_supp]
    test_in_supp_ratio = float(np.mean(is_in_supp))

    cv_splits = list(
        KFold(
            n_splits=n_folds, shuffle=True, random_state=rep_random_seed
        ).split(X_train)
    )

    test_scores, best_params = {}, {}
    best_cv_scores, cv_avg_in_supp_ratios = {}, {}

    for method in param_grids.keys():
        tuning_result = tune_params(
            X_train, cv_splits, method, param_grids[method],
            rep_idx=rep_idx, random_seed=rep_random_seed,
        )

        if tuning_result.best_model is not None:
            with np.errstate(invalid="ignore"):
                test_score = float(
                    np.mean(
                        tuning_result.best_model.score_samples(
                            X_test_in_supp
                        )
                    )
                )
            if np.isnan(test_score) or np.isposinf(test_score):
                warnings.warn(
                    f"At iteration {rep_idx}, {method.upper()} produced an "
                    "invalid test score; recording the repetition as failed."
                )
                test_score = np.nan

            test_scores[method] = test_score
        else: 
            warnings.warn(
                f"At iteration {rep_idx}, it fails to train {method.upper()} "
                "with the best parameters selected from cross-validation."
            )
            test_scores[method] = np.nan

        best_params[method] = [
            tuning_result.best_params[name]
            for name in sorted(param_grids[method])
        ]
        best_cv_scores[method] = float(tuning_result.best_score)
        cv_avg_in_supp_ratios[method] = float(
            tuning_result.cv_avg_in_supp_ratio
        )

    return {
        "test_scores": test_scores,
        "best_params": best_params,
        "best_cv_scores": best_cv_scores,
        "cv_avg_in_supp_ratios": cv_avg_in_supp_ratios,
        "test_in_supp_ratio": test_in_supp_ratio,
    }
