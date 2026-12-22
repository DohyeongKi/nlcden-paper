from copy import deepcopy
import hashlib
import json

import numpy as np


# Shared by every exoplanet radius grid configuration.
RADIUS_NLC_V_VALUES = tuple(np.logspace(1.0, 3.0, num=20).tolist())
RADIUS_LC_V_VALUES = (0.0,)
RADIUS_TV_V_VALUES = tuple(np.logspace(1.0, 3.0, num=20).tolist())
RADIUS_GM_N_COMPONENTS = tuple(range(2, 11))

# KDE candidates for each grid configuration.
RADIUS_KDE_WITH_EXPONENTIAL_KERNELS = (
    "gaussian",
    "epanechnikov",
    "exponential",
)
RADIUS_KDE_WITH_EXPONENTIAL_BANDWIDTHS = tuple(
    np.logspace(-3, -1, num=10).tolist()
)
RADIUS_KDE_WITHOUT_EXPONENTIAL_KERNELS = (
    "gaussian",
    "epanechnikov",
)
RADIUS_KDE_WITHOUT_EXPONENTIAL_BANDWIDTHS = tuple(
    np.logspace(-2, -1, num=10).tolist()
)

_RADIUS_KDE_GRID_SPECS = {
    "kde-with-exponential": (
        RADIUS_KDE_WITH_EXPONENTIAL_KERNELS,
        RADIUS_KDE_WITH_EXPONENTIAL_BANDWIDTHS,
    ),
    "kde-without-exponential": (
        RADIUS_KDE_WITHOUT_EXPONENTIAL_KERNELS,
        RADIUS_KDE_WITHOUT_EXPONENTIAL_BANDWIDTHS,
    ),
}


def get_grid_tags(variable):
    if variable not in _GRID_REGISTRY:
        available_variables = ", ".join(sorted(_GRID_REGISTRY))
        raise ValueError(
            f"Unsupported variable {variable!r}. "
            f"Available variables: {available_variables}."
        )

    return tuple(_GRID_REGISTRY[variable])


def get_param_grids(variable, grid_tag):
    available_tags = get_grid_tags(variable)
    if grid_tag not in available_tags:
        available_tag_names = ", ".join(sorted(available_tags))
        raise ValueError(
            f"Unsupported grid tag {grid_tag!r} for {variable!r}. "
            f"Available tags: {available_tag_names}."
        )

    return deepcopy(_GRID_REGISTRY[variable][grid_tag])


def _make_grid(
    *, nlc_v_values, lc_v_values, tv_v_values, kde_kernels,
    kde_bandwidths, gm_n_components,
):
    kernels = list(kde_kernels)
    bandwidths = [float(value) for value in kde_bandwidths]

    if not kernels:
        raise ValueError("The KDE kernel grid must not be empty.")
    if not bandwidths:
        raise ValueError("The KDE bandwidth grid must not be empty.")
    if any(value <= 0 for value in bandwidths):
        raise ValueError("KDE bandwidths must be positive.")

    return {
        "nlc": {
            "V": list(nlc_v_values),
        },
        "lc": {
            "V": list(lc_v_values),
        },
        "tv": {
            "V": list(tv_v_values),
        },
        "kde": {
            "kernel": kernels,
            "bandwidth": bandwidths,
        },
        "gm": {
            "n_components": list(gm_n_components),
        },
    }


_GRID_REGISTRY = {
    "radius": {
        grid_tag: _make_grid(
            nlc_v_values=RADIUS_NLC_V_VALUES,
            lc_v_values=RADIUS_LC_V_VALUES,
            tv_v_values=RADIUS_TV_V_VALUES,
            kde_kernels=kde_kernels,
            kde_bandwidths=kde_bandwidths,
            gm_n_components=RADIUS_GM_N_COMPONENTS,
        )
        for grid_tag, (
            kde_kernels,
            kde_bandwidths,
        ) in _RADIUS_KDE_GRID_SPECS.items()
    },
}


def get_grid_sha256(param_grids):
    payload = json.dumps(
        param_grids, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
