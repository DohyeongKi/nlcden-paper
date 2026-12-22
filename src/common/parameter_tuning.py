from itertools import product
import warnings

import numpy as np

from estimators import ESTIMATOR_NAMES, make_estimator


def tune_params(
    X_train, cv_splits, method, param_grid, *, rep_idx=0, random_seed=910
):
    if method not in ESTIMATOR_NAMES:
        raise ValueError(f"Unsupported method: {method!r}")

    param_names = sorted(param_grid)
    param_val_lists = [param_grid[name] for name in param_names]
    param_combs = [
        dict(zip(param_names, param_comb))
        for param_comb in product(*param_val_lists)
    ]

    cv_scores = np.full((len(param_combs), len(cv_splits)), np.nan)
    cv_in_supp_ratios = np.full(len(cv_splits), np.nan)
    for split_idx, (train_idx, test_idx) in enumerate(cv_splits):
        X_cv_train = X_train[train_idx]
        X_cv_test = X_train[test_idx]

        is_in_supp = (
            (X_cv_test.ravel() >= np.min(X_cv_train)) 
            & (X_cv_test.ravel() <= np.max(X_cv_train))
        )
        if not any(is_in_supp):
            warnings.warn(
                f"At iteration {rep_idx}, all test data for split {split_idx} "
                "are outside of the support of training data."
            )
            continue
        X_cv_test_in_supp = X_cv_test[is_in_supp]
        cv_in_supp_ratios[split_idx] = np.mean(is_in_supp)

        for param_comb_idx, param_comb in enumerate(param_combs):
            try:    
                model = make_estimator(
                    method, param_comb, random_seed=random_seed,
                )
                model.fit(X_cv_train)
                cv_scores[param_comb_idx, split_idx] = np.mean(
                    model.score_samples(X_cv_test_in_supp)
                )
            except Exception as err:
                warnings.warn(
                    f"At iteration {rep_idx}, error occurred for "
                    f"split {split_idx} while training {method.upper()} with "
                    "the following parameters:\n"
                    f"\t{param_comb}\n"
                    f"Error message: {str(err)}"
                )
    
    valid_splits = ~np.all(np.isnan(cv_scores), axis=0)
    if not np.any(valid_splits):
        cv_mean_scores = np.full(len(param_combs), np.nan)
    else:
        valid_scores = cv_scores[:, valid_splits]
        cv_mean_scores = np.mean(valid_scores, axis=1)
    
    if np.all(np.isnan(cv_mean_scores)):
        raise RuntimeError(
            f"At iteration {rep_idx}, all cross-validation scores are NaN "
            f"for {method.upper()}. Cannot select the best parameters."
        )
    
    best_param_comb_idx = np.nanargmax(cv_mean_scores)
    best_param_comb = param_combs[best_param_comb_idx]
    best_score = cv_mean_scores[best_param_comb_idx]
    cv_avg_in_supp_ratio = np.mean(cv_in_supp_ratios)
    
    try:
        best_model = make_estimator(
            method, best_param_comb, random_seed=random_seed,
        )
        best_model.fit(X_train)
    except Exception as err:
        warnings.warn(
            f"At iteration {rep_idx}, error occurred while training " 
            f"{method.upper()} with the following parameters selected "
            "from cross-validation:\n"
            f"\t{best_param_comb}\n"
            f"Error message: {str(err)}"
        )
        best_model = None

    return TuningResults(
        best_model, best_param_comb, best_score, cv_avg_in_supp_ratio
    )


class TuningResults:
    def __init__(
        self, best_model, best_param_comb, best_score, cv_avg_in_supp_ratio
    ):
        self.best_model = best_model
        self.best_params = best_param_comb
        self.best_score = best_score
        self.cv_avg_in_supp_ratio = cv_avg_in_supp_ratio
