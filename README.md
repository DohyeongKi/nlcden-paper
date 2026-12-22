# Nearly Log-Concave Density Estimation

This repository contains the code and data needed to reproduce the two
numerical studies in the paper
[*Nearly Log-Concave Density Estimation*](https://arxiv.org/abs/2612.34126): a
shifted-lognormal-mixture simulation study and an exoplanet-radius
application.

The experiments use version 0.1.0 of
[`nlcden`](https://github.com/DohyeongKi/nlcden), a Python package for
nearly log-concave density estimation.


## Repository structure

```text
.
├── data/
│   └── exoplanet/
├── plots/
│   ├── exoplanet/
│   └── lognormal_mixt/
├── results/
│   ├── exoplanet/
│   └── lognormal_mixt/
├── scripts/
│   ├── run_all.sh
│   ├── run_exoplanet.sh
│   └── run_lognormal_mixt.sh
└── src/
    ├── common/
    ├── exoplanet/
    └── lognormal_mixt/
```

- **`data/`** contains the exoplanet data and metadata used in the paper.
- **`scripts/`** contains shell scripts that run the experiments.
- **`results/`** contains repeated-experiment outputs.
- **`plots/`** contains generated figures and metadata.


## Exoplanet data

The exoplanet-radius data were retrieved from the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) on
December 14, 2026. The snapshot was obtained from the Planetary Systems
Composite Parameters table, `pscomppars`, through the archive's
synchronous Table Access Protocol (TAP) endpoint. The archive identifies
this data product with
[DOI 10.26133/NEA13](https://doi.org/10.26133/NEA13).

The query was:

```sql
select pl_name,pl_radj
from pscomppars
order by pl_name
```

The resulting files are:

```text
data/exoplanet/exoplanet_radius_2026-12-14.csv
data/exoplanet/exoplanet_radius_2026-12-14.metadata.json
```

The snapshot contains 6,477 planet rows, of which 6,427 have a reported
radius in Jupiter-radius units. The JSON sidecar records the snapshot's
provenance, summary counts, and SHA-256 checksum.

The experiment scripts use this checked-in dated snapshot and do not
download a newer version automatically. To obtain the archive's current
state independently, run:

```bash
python src/exoplanet/data_snapshot.py
```

This command creates a newly dated CSV and metadata sidecar. A newly
downloaded snapshot is not automatically substituted for the dated
snapshot used in the paper and therefore does not reproduce the exact
paper data without additional code changes.


## Software environment

The complete software environment, including the exact dependency
versions used for the experiments, is specified in
[`environment.yml`](environment.yml). Create the environment with:

```bash
conda env create -f environment.yml
```

`nlcden` solves its optimization problems through CVXPY. In particular,
the experiments use MOSEK as their primary convex optimization solver.
MOSEK requires a valid license. Free academic licenses are available
through the
[MOSEK Academic Licenses program](https://www.mosek.com/products/academic-licenses/).


## Running the experiments

From the repository root, run all experiments with:

```bash
./scripts/run_all.sh
```

`run_all.sh` executes the complete lognormal-mixture workflow first and
the complete exoplanet workflow second.

To run only one workflow, use:

```bash
./scripts/run_lognormal_mixt.sh
./scripts/run_exoplanet.sh
```

The shell scripts use `python` by default. To select a particular
interpreter, set `PYTHON_EXECUTABLE`:

```bash
PYTHON_EXECUTABLE=/path/to/python ./scripts/run_all.sh
```

Each repeated experiment writes to a result directory that is treated as
immutable. Before starting, the shell script stops if that directory
already exists. When intentionally rerunning an experiment, remove the
corresponding result directory. By contrast, generated figures and their
metadata sidecars may be replaced.

The repeated experiments use all available processors by default
(`n_jobs=-1`) and may take considerable time and memory.


## Generated outputs and provenance

The lognormal-mixture workflow writes:

```text
plots/lognormal_mixt/n500_density_plot_split.pdf
plots/lognormal_mixt/n500_density_plot_split.metadata.json

results/lognormal_mixt/n200/
results/lognormal_mixt/n500/
results/lognormal_mixt/n1000/
results/lognormal_mixt/n2000/

plots/lognormal_mixt/n200_n500_n1000_n2000_rank_plot.pdf
plots/lognormal_mixt/n200_n500_n1000_n2000_rank_plot.metadata.json
```

The exoplanet workflow writes:

```text
plots/exoplanet/radius/kde-with-exponential/density_plot_split.pdf
plots/exoplanet/radius/kde-with-exponential/density_plot_split.metadata.json

results/exoplanet/radius/kde-without-exponential/

plots/exoplanet/radius/kde-without-exponential/rank_plot.pdf
plots/exoplanet/radius/kde-without-exponential/rank_plot.metadata.json
```

Each repeated-experiment result directory contains cross-validation
scores and either test scores or squared Hellinger distances, along with
selected parameters, the parameter grid, and `run_metadata.json`. The
metadata file records the data provenance or generation settings, analysis
configuration, estimator settings, and run timing. Each generated figure
also has a JSON sidecar describing the data, analysis configuration,
estimator settings, and visual settings used to produce it.

## Python script descriptions

### Shared modules

| Script | Role |
| --- | --- |
| [`src/common/estimators.py`](src/common/estimators.py) | Defines the five supported density estimators and constructs them. |
| [`src/common/parameter_tuning.py`](src/common/parameter_tuning.py) | Tunes estimator parameters by cross-validation. |
| [`src/common/real_data_analysis.py`](src/common/real_data_analysis.py) | Implements full-data fitting and repeated train/test split experiments for real data. |
| [`src/common/simulation.py`](src/common/simulation.py) | Implements single and repeated simulated-data analyses. |
| [`src/common/result_files.py`](src/common/result_files.py) | Defines filenames for repeated-experiment results. |

### Lognormal-mixture workflow

| Script | Role |
| --- | --- |
| [`src/lognormal_mixt/density.py`](src/lognormal_mixt/density.py) | Defines the fixed shifted-lognormal mixture. |
| [`src/lognormal_mixt/parameter_grids.py`](src/lognormal_mixt/parameter_grids.py) | Defines the simulation parameter grid. |
| [`src/lognormal_mixt/density_plot.py`](src/lognormal_mixt/density_plot.py) | Runs a single simulated-data analysis and generates the split density plot in Figure 1. |
| [`src/lognormal_mixt/repeated_experiment.py`](src/lognormal_mixt/repeated_experiment.py) | Runs repeated simulations for one requested sample size. |
| [`src/lognormal_mixt/rank_plot.py`](src/lognormal_mixt/rank_plot.py) | Ranks squared Hellinger distances within each repetition for each sample size and generates Figure 2. |

### Exoplanet workflow

| Script | Role |
| --- | --- |
| [`src/exoplanet/data_snapshot.py`](src/exoplanet/data_snapshot.py) | Downloads a dated NASA Exoplanet Archive snapshot. |
| [`src/exoplanet/data_loading.py`](src/exoplanet/data_loading.py) | Loads and transforms the exoplanet data. |
| [`src/exoplanet/parameter_grids.py`](src/exoplanet/parameter_grids.py) | Defines the exoplanet parameter grids. |
| [`src/exoplanet/density_plot.py`](src/exoplanet/density_plot.py) | Fits the density estimators to all nonmissing radius observations and generates Figure 3. |
| [`src/exoplanet/repeated_experiment.py`](src/exoplanet/repeated_experiment.py) | Runs repeated train/test split experiments. |
| [`src/exoplanet/rank_plot.py`](src/exoplanet/rank_plot.py) | Ranks test scores within each repetition and generates Figure 4. |
