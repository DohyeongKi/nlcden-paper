from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


_VARIABLE_SPECS = {
    "radius": {
        "source_column": "pl_radj",
        "transform": "log10",
        "analysis_scale": "log10(R_p/R_J)",
    },
}


def get_exoplanet_variable_spec(variable):
    if variable not in _VARIABLE_SPECS:
        available_variables = ", ".join(sorted(_VARIABLE_SPECS))
        raise ValueError(
            f"Unsupported exoplanet variable {variable!r}. "
            f"Available variables: {available_variables}."
        )

    return deepcopy(_VARIABLE_SPECS[variable])


def load_exoplanet_variable(data_path, variable):
    variable_spec = get_exoplanet_variable_spec(variable)
    value_column = variable_spec["source_column"]
    transform = variable_spec["transform"]

    data_path = Path(data_path)
    metadata_path = data_path.with_suffix(".metadata.json")
    with metadata_path.open(encoding="utf-8") as file:
        data_metadata = json.load(file)

    data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if data_sha256 != data_metadata["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {data_path}: expected "
            f"{data_metadata['sha256']}, received {data_sha256}."
        )

    exoplanet = pd.read_csv(data_path)
    if exoplanet.columns.tolist() != data_metadata["columns"]:
        raise ValueError(
            f"Unexpected columns in {data_path}: "
            f"{exoplanet.columns.tolist()}."
        )
    if len(exoplanet) != data_metadata["row_count"]:
        raise ValueError(
            f"Unexpected row count in {data_path}: expected "
            f"{data_metadata['row_count']}, received {len(exoplanet)}."
        )
    if exoplanet["pl_name"].isna().any():
        raise ValueError("The data snapshot contains a missing planet name.")
    if exoplanet["pl_name"].duplicated().any():
        raise ValueError("The data snapshot contains duplicate planet names.")

    exoplanet = exoplanet.sort_values("pl_name")
    if value_column not in exoplanet.columns:
        raise ValueError(
            f"The data snapshot does not contain the {value_column!r} column "
            f"required for variable {variable!r}."
        )

    nonmissing_counts = data_metadata.get("nonmissing_counts", {})
    if value_column not in nonmissing_counts:
        raise ValueError(
            f"The snapshot metadata does not contain a nonmissing count for "
            f"column {value_column!r}."
        )

    values = exoplanet[value_column].dropna().to_numpy(dtype=float)
    expected_nonmissing = nonmissing_counts[value_column]
    if values.size != expected_nonmissing:
        raise ValueError(
            f"Unexpected nonmissing value count for {variable!r} in "
            f"{data_path}: expected {expected_nonmissing}, received "
            f"{values.size}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Values for {variable!r} must be finite.")

    if transform == "log10":
        if np.any(values <= 0):
            raise ValueError(
                f"Values for {variable!r} must be positive before log10 "
                "scaling."
            )
        values = np.log10(values)
    elif transform != "identity":
        raise RuntimeError(
            f"Unsupported transform {transform!r} configured for exoplanet "
            f"variable {variable!r}."
        )

    return values, data_metadata, data_sha256
