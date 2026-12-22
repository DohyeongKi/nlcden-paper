"""Stable filenames for repeated-experiment result bundles."""


PARAMETER_GRID_FILENAME = "parameter_grid.json"
RUN_METADATA_FILENAME = "run_metadata.json"

BEST_CV_SCORES_FILENAME = "best_cv_scores.csv"
CV_AVG_IN_SUPP_RATIOS_FILENAME = "cv_avg_in_supp_ratios.csv"
SQUARED_HELLINGER_DISTANCES_FILENAME = "squared_hellinger_distances.csv"
TEST_IN_SUPP_RATIO_FILENAME = "test_in_supp_ratio.csv"
TEST_SCORES_FILENAME = "test_scores.csv"


def get_best_params_filename(method):
    """Return the result filename for one method's selected parameters."""
    return f"{method}_best_params.csv"
