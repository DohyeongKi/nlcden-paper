from copy import deepcopy
import hashlib
import json

import numpy as np


# Parameter candidates for the lognormal-mixture experiments.
NLC_V_VALUES = tuple(np.logspace(0.0, 2.0, num=20).tolist())
LC_V_VALUES = (0.0,)
TV_V_VALUES = tuple(np.logspace(0.0, 2.0, num=20).tolist())
GM_N_COMPONENTS = tuple(range(2, 6))

KDE_KERNELS = (
    "gaussian",
    "epanechnikov",
    "exponential",
)
KDE_BANDWIDTHS = tuple(
    np.logspace(-1.0, 0.0, num=10).tolist()
)


def get_param_grids():
    return deepcopy(_PARAM_GRIDS)


def _make_grid():
    return {
        "nlc": {
            "V": list(NLC_V_VALUES),
        },
        "lc": {
            "V": list(LC_V_VALUES),
        },
        "tv": {
            "V": list(TV_V_VALUES),
        },
        "kde": {
            "kernel": list(KDE_KERNELS),
            "bandwidth": list(KDE_BANDWIDTHS),
        },
        "gm": {
            "n_components": list(GM_N_COMPONENTS),
        },
    }


_PARAM_GRIDS = _make_grid()


def get_grid_sha256(param_grids):
    payload = json.dumps(
        param_grids,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
