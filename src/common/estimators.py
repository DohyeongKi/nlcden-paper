from nlcden import NLCDensity
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity


GM_N_INIT = 10

_ESTIMATOR_FACTORIES = {
    "nlc": NLCDensity,
    "lc": lambda **kwargs: NLCDensity(method="lc", **kwargs),
    "tv": lambda **kwargs: NLCDensity(method="tv", **kwargs),
    "gm": lambda **kwargs: GaussianMixture(n_init=GM_N_INIT, **kwargs),
    "kde": KernelDensity
}

ESTIMATOR_NAMES = tuple(_ESTIMATOR_FACTORIES)


def make_estimator(method, params, *, random_seed):
    estimator_params = dict(params)
    if method == "gm":
        estimator_params["random_state"] = random_seed

    return _ESTIMATOR_FACTORIES[method](**estimator_params)
